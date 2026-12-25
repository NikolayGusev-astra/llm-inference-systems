---
chapter: 8
slug: 08-batching
title: "Модуль 08: Непрерывный батчинг и обработка входа по частям"
summary: "Как планировщик совмещает prefill и генерацию, откуда берутся паузы у соседей и что показывает симулятор очереди."
---

# LLM Inference Systems. Модуль 08: Непрерывный батчинг и обработка входа по частям

Один запрос на одном GPU — это почти всегда расточительство: на шаге декодинга карта читает 16 ГБ весов 8B-модели, чтобы выдать один токен, и загрузка памяти держится на уровне 100%, а ALU простаивает. Батчинг — единственный способ вернуть потраченные гигабайты, но наивный батчинг (собрали пачку запросов, ждём, пока завершится самый длинный) возвращает потери в другом месте: слоты батча простаивают, пока один длинный запрос добивает свои 2000 токенов. Continuous batching решает это, превращая батч в поток: завершившиеся запросы выходят на каждом шаге, новые входят на каждом шаге, шедулер работает как цикл событий. Дальше всплывает вторая проблема — префилл одного запроса блокирует декодинг всех остальных, и её лечат чанкерной префиллой (chunked prefill), которая режет длинный префилл на куски по бюджету токенов на шаг.


В этом модуле мы разберём арифметику простоя статического батчинга, устроим шедулер как цикл событий с очередями и вытеснением, посчитаем roofline-числа для prefill и decode на H100, выведем формулы TTFT и TPOT при чанкерной префилле и построим симулятор, на котором сравним три политики на пуассоновском трафике. Источники — Orca (OSDI'22), vLLM (SOSP'23), неделя 3 из tiny-llm.

## Один шаг декодинга: сколько стоит и что упирается

Фиксируем конфигурацию, на которой будем считать всё дальше. Учебная модель класса 8B (не точная конфигурация Qwen3-8B): `n_layers=32`, `d_model=4096`, `n_heads=32`, `n_kv_heads=8` (GQA), `head_dim=128`, ~8·10⁹ параметров. Железо — H100 SXM: HBM3 80 ГБ, пропускная способность 3.35 ТБ/с, в этом примере примем эффективную производительность 350 Тфлопс.

Веса в bf16: `2 байта × 8·10⁹ = 16 ГБ`. Время их чтения: `16 ГБ / 3.35 ТБ/с = 4.78 мс`.

KV-кэш на один токен считается по формуле:

```
kv_per_token = 2 (K и V) × n_layers × n_kv_heads × head_dim × bytes
             = 2 × 32 × 8 × 128 × 2 = 131 072 Б = 128 КиБ
```

Отсюда: 4096 токенов одного запроса — `4096 × 128 КиБ = 512 МиБ`. Восемь запросов по 4096 токенов — 4 ГиБ, то есть четверть весов и заметная доля трафика.

Шаг декодинга при батче B: читаем веса (16 ГБ) плюс весь KV-кэш батча, считаем `2 × N × B` флопс. Для B=32 и средней длины 1024 токена:

```
память: 16 ГБ + 32 × 1024 × 128 КиБ = 16 ГБ + 4 ГиБ ≈ 20.295 ГБ → 6.06 мс
compute: 2 × 8·10⁹ × 32 = 512 Гфлоп → 512·10⁹ / (350·10¹²) = 1.46 мс
```

Упираемся в память: 6 мс на шаг, 32 токена за шаг → 5300 tok/s. При батче 1 тот же шаг стоит 4.8 мс и даёт 208 tok/s. Разница в 25 раз — вот вся мотивация батчинга в одном сравнении.

## Статический батчинг: арифметика простоя

Static batching (он же request-level batching, как в исходном HF `generate` с `num_beams`-подобной пачкой): набираем B запросов, гоняем их синхронно до тех пор, пока не завершится последний, и только потом берём следующую пачку. Все запросы платят за самого длинного.

Схема для B=8, где R0 просит 2000 выходных токенов, а R1…R7 — по 50:

```
шаг:        0      50              500                    2000
R0 (2000)   [=================================================]
R1 (50)     [====]
R2 (50)     [====]
R3 (50)     [====]
R4 (50)     [====]
R5 (50)     [====]
R6 (50)     [====]
R7 (50)     [====]
            ^^^^^^ 7 слотов простаивают 1950 шагов ^^^^^^^^^^^^^
```

Занятость слотов: полезных токен-шагов `2000 + 7×50 = 2350`, всего слотов `8 × 2000 = 16 000`. Утилизация — **14.7%**. Восемьдесят пять процентов оплаченного времени GPU не производит ничего.

Переведём в абсолютные числа. Шаг декодинга батча 8 при среднем KV около 1000 токенов на запрос: `16 ГБ + 8×1024×128 КиБ ≈ 17.07 ГБ → 5.1 мс`. Полный проход — `2000 × 5.1 мс = 10.2 с`. За это время выдано 2350 токенов → **230 tok/s**, тогда как на полностью занятом батче из 8 одинаково длинных запросов та же карта даёт `8 / 5.1 мс ≈ 1570 tok/s`. Потеря в 6.8 раза, и она целиком из-за формы распределения длин, а не из-за железа.

Второй эффект — head-of-line blocking на уровне очереди: пока пачка не доедет, следующий клиент не начнёт обрабатываться вообще. При потоке 10 req/s и среднем времени пачки 10 с в очереди копится ~100 запросов, и TTFT последнего измеряется минутами. Очередь растёт быстрее, чем разгружается, — это уже не деградация, а отказ в обслуживании.

Есть и третий, менее очевидный слой: даже если бы все запросы были одной длины, статический батч требует резервировать KV под максимально возможную длину заранее (contiguous allocation, как в Orca/FasterTransformer). Резерв `max_len=4096` на запрос — это `4096 × 128 КиБ = 512 МиБ`; при пуле 8 ГиБ влезает 16 запросов, а при средней реальной длине 2200 токенов полезно используется 54% пула. PagedAttention снимает это ограничение (о нём ниже), но сам по себе не спасает от простоя по длинам.

## Continuous batching: шедулер как цикл событий

Идея Orca: батч — не множество, а расписание. На каждом шаге итерации шедулер смотрит, кто завершился, убирает их, добирает из очереди новых и только потом формирует вход для модели. Границы батча размываются: один и тот же «батч» на шаге 1 и на шаге 500 содержит разные запросы.

```
время →   шаг 1   шаг 50        шаг 200          шаг 2000
R0        [================================================]
R1        [====]
R2        [====] R9  [==============]
R3        [====] R10    [===================]
R4        [====] R11        [======]
...
новые:    R8,R9  R10,R11,R12  R13,R14   ...   (входят по мере появления слотов)
```

Формально у шедулера три состояния на запрос: `WAITING` (в очереди, префилл не начат), `RUNNING` (в текущем батче, генерирует), `FINISHED` (освободил KV). Скелет цикла — обычный event loop, ничем не отличается от сетевого:

```
while есть WAITING или RUNNING:
    освободить KV завершившихся (RUNNING → FINISHED)
    пополнить running из waiting, сколько влезает по KV и по бюджету токенов
    если running пуст: продвинуть время до ближайшего прихода
    построить батч: префилл-часть + декод-часть

    forward(running)                      # один или два вызова модели
    sample(running)                       # по одному токену каждому
    t += max(t_mem_floor, tokens * t_tok) # бюджет шага
    записать метрики: TTFT, TPOT, tok/s
```

Псевдокод намеренно не различает «префилл-часть» и «декод-часть»: в модели vLLM V1 всё считается токенами, и шаг — это просто «сколько токенов мы готовы прогнать за раз». Именно этот бюджет (`max_num_batched_tokens`) и есть ручка, которой настраивают компромисс ниже.

## Prefill vs decode в одном батче

Префилл и декод — два разных режима работы одного и того же набора весов.

**Prefill** обрабатывает `T` токенов за один проход: FLOPs ≈ `2·P·T` (плюс внимание `O(L·T²·d)`). Для 7B и `T=2048` это `2 · 7e9 · 2048 ≈ 28.7 ТФЛОП`. При 400 ТФЛОП/с эффективных (≈40% MFU от 989 ТФЛОП/с BF16 у H100 SXM) — **~72 мс**. Арифметическая интенсивность высокая, упираемся в счёт: **compute-bound**.

**Decode** выдаёт 1 токен на запрос, но обязан прочитать все веса: `2·P` байт = 14 ГБ в BF16. При 3.35 ТБ/с HBM — **~4.2 мс на шаг**, и это не зависит от `B`, пока счёт не догонит чтение. Точка перелома — ridge point `989/3.35 ≈ 295` ФЛОП/байт, то есть `B ≈ 295` (с поправкой на реальные 40–50% MFU — `B ≈ 120–150`). До этого порога декод **memory-bound**, и добавление запросов в батч почти бесплатно.

Отсюда простая арифметика шага:

```
t_step ≈ max( t_mem , (n_decode + n_prefill_tokens) · t_tok )
t_mem = 14 ГБ / 3.35 ТБ/с ≈ 4.2 мс      # чтение весов
t_tok = 2·7e9 / 400e12 ≈ 35 мкс           # один токен счёта
```

Подставим 32 декода и префилл на 2048 токенов: `(32 + 2048) · 35 мкс ≈ 73 мс`. Все 32 клиента вместо 4.2 мс ждут следующий токен примерно 73 мс. При лимите 50 мс на межтокенный интервал это нарушение у каждого. Среднее время на токен за весь ответ (TPOT) при этом вполне может уложиться в лимит.

**Chunked prefill** делит длинный промпт на порции. У отдельной порции есть предел `B_chunk`, а у всего шага свой бюджет `max_num_batched_tokens`. Два промпта по 80 токенов каждый могут уложиться в первый лимит и вместе превысить второй.

```
TTFT ≈ W_queue + ceil(L / B_chunk) · t_step
TPOT ≈ t_step  (для остальных запросов в батче)
throughput ≈ B_active / t_step
```

Сколько токенов можно добавить, не удлиняя шаг в этой модели? `4.2 мс / 35 мкс = 120` на **весь** батч. Из них 32 уже заняты декодом. На префилл остаётся 88, так что промпту из 2048 токенов понадобятся 24 шага, или 100.8 мс без очереди. Если отдать префиллу все 120, полный шаг займёт `152 · 35 мкс = 5.32 мс`. Выбирайте, кто подождёт: новый клиент или те, кто уже читает ответ.

В [SLOWeave](https://arxiv.org/abs/2609.07883v1) считают в обратную сторону. Когда надо выдать ближайший токен из всех активных ответов? Сколько времени осталось? По монотонной модели стоимости выбирают самую большую порцию, с которой смешанный шаг по прогнозу ещё успеет к этому сроку. Если даже один декод без префилла уже опаздывает, дробление не спасёт. Гарантия требует точного прогноза и монотонной зависимости времени шага от размера порции. В `step_cost` ниже затраты фаз складываются: по этой учебной функции нельзя выбирать порог для реального ускорителя.

Отдельная тонкость: chunked prefill не бесплатен по KV. Запрос, который префиллится, уже занимает блоки под свой контекст и висит в `RUNNING`, то есть конкурирует за пул с теми, кто декодит. При длинном промпте и маленьком пуле это провоцирует преемпцию (ниже).

### Почему чат замолкает посреди фразы

Вопрос короткий, первые слова уже на экране. Затем полсекунды тишины. Время до первого токена у этого ответа прекрасное. Где искать задержку?

Посмотри, что в эту секунду делал сервер **для другого клиента**. Пока чат генерирует продолжение по одному токену, агент присылает длинный документ. Планировщик разбивает его обработку на части. Если очередная часть попадает в один шаг с генерацией, читатель ждёт окончания общего шага. Разбиение ограничивает объём работы за шаг, но само по себе не задаёт верхнюю границу паузы в миллисекундах.

В [опыте E7 из KV Handbook](https://github.com/sernote/kv-handbook/blob/c95aa81d99d0fccdf96a45711f28aed180ee3fcf/src/data/benchmarks/e7-streaming-itl.json) восемь клиентов непрерывно запрашивали генерацию. В двух сериях каждые две секунды добавлялся запрос с префиксом из 32 768 токенов и новым хвостом из 32. В одной серии начало менялось, в другой общий префикс заранее прогрели. Модель Qwen3-4B-Instruct-2507, RTX PRO 6000 Blackwell, vLLM 0.35.0. Обработка входа по частям была включена. Окно подачи нагрузки в каждом режиме составляло 35 секунд.

| Что добавили к восьми клиентам | p99 паузы у этих клиентов, мс | Их завершённые запросы |
|---|---:|---:|
| Ничего | 7,47 | 152 |
| Длинный вход с разным началом | 574,35 | 24 |
| Длинный вход с прогретым началом | 17,24 | 136 |

Я бы начал разбор с последней строки. Прогрев вернул большую часть пропускной способности, но даже при нём паузы по p99 остались длиннее, чем в контроле. Если у чата предел 15 мс, ни один из двух смешанных режимов не годится. При пределе 25 мс проходит один. У одной и той же оптимизации получилось два разных решения.

В [коде опыта](https://github.com/sernote/kv-handbook/blob/c95aa81d99d0fccdf96a45711f28aed180ee3fcf/notebooks/e7_streaming_itl_interference.py) интервалы между порциями потока собраны у клиента в общую выборку. Это не время одного вычисления на GPU и не доля ответов, в которых кто-то заметил паузу. Один ответ может дать много интервалов. Чтобы узнать, скольким людям помешал сосед, возьми максимальную паузу каждого ответа и посчитай ответы с превышением порога. По трём строкам таблицы этого уже не восстановить.

Для проверки причины на другом сервере сохрани расписание запросов и длину вывода. Меняй только повторяемость начала документа. Если пауза видна у клиента, а сервер продолжал равномерно выдавать порции, сначала проверь буферизацию по пути. Уменьшать блок обработки входа в таком случае рано. Как читать такой журнал, разберём в [практикуме по диагностике](27-inference-clinic.md).

## Политики шедулера

**FCFS + приоритет декода.** Сначала выделяем по токену тем, кто уже генерирует, затем отдаём остаток префиллам в порядке очереди. Это защищает место в батче, но не длительность шага.

**Admission control.** Различайте число активных запросов (`max_num_seqs`), бюджет шага и ёмкость KV-пула. Если резервируем весь ответ заранее и не вытесняем активные блоки, проверяем `ceil((prompt + max_new) / block_size) ≤ pool`. Запрос, который не поместится даже в пустой пул, отклоняем сразу. Если место занято соседями, есть смысл подождать. В [модуле 12](12-final.md) эти проверки разделены между `add` и `_can_admit`.

## Дефолты шедулеров: привязка к версии обязательна

Политики из раздела выше выглядят как стабильная константа, но это не так: **дефолты меняются между версиями**. Пример на SGLang: в **v0.4.0** дефолтная политика шедулера — `lpm` (longest prefix match, жадное переиспользование префиксов), в **v0.5.18** (авг. 2026) дефолт — **`fcfs`** (порядок прихода). Чтение документации «какой дефолт» без указания версии — источник тихих ошибок планирования ёмкости; любое утверждение о поведении шедулера в этом модуле привязано к версии.

Сравнивая две политики, повторите одну трассу на одном движке с одинаковым бюджетом шага. Смена движка одновременно меняет и ядра, и работу с памятью. Разницу в токенах за секунду тогда нельзя приписать одному планировщику.

---

## Задание 08.1: симулятор шедулера

**Интерфейс**

```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class Req:
    rid: int
    arrival: float          # мс от начала симуляции
    prompt_len: int
    out_len: int
    prefill_done: int = 0   # сколько токенов промпта уже посчитано
    generated: int = 0      # сколько токенов сгенерировано
    first_tok: Optional[float] = None
    finish: Optional[float] = None


def simulate(
    policy: str,                          # "static" | "continuous" | "chunked"
    requests: list[Req],                  # отсортированы по arrival
    *,
    max_num_seqs: int = 32,
    max_num_batched_tokens: int = 8192,
    chunk: int = 512,
) -> tuple[list[Req], float]:
    """Возвращает те же объекты Req с заполненными first_tok/finish
    и общее время симуляции в миллисекундах."""
```

**Что подать на вход.** Пуассоновский поток на `duration_s = 30` при `rate_rps = 16`: интервалы — `rng.expovariate(rate)`; `prompt_len` — lognormal(μ=ln 700, σ=0.9), обрезанный в `[64, 4096]`; `out_len` — lognormal(μ=ln 110, σ=0.6), обрезанный в `[16, 384]`. Сид фиксирован (`random.Random(1234)`), чтобы три политики гоняли **один и тот же** трафик — иначе сравнение бессмысленно.

Модель стоимости шага (мс), общая для всех политик:

```
step = STEP_OVERHEAD + PREFILL_MS_PER_TOKEN * prefill_tokens
                     + (DECODE_BASE + DECODE_PER_SEQ * n_decode if n_decode else 0)
```

**Что ожидать.** Сравните три политики на одной трассе. Разбиение префилла ограничивает вклад одного запроса в шаг, но не гарантирует снижения p95. Все `Req` обязаны иметь непустой `finish`, иначе шедулер завис.

---

## Задание 08.2: непрерывный батч-декодинг в torch

**Интерфейс**

```python
def bench(policy: str, out_lens: list[int], batch_size: int) -> tuple[int, float, int]:
    """policy: "pad_to_max" | "continuous".
    Возвращает (сгенерировано_токенов, секунды, число_вызовов_модели)."""
```

**Что подать на вход.** 64 запроса с разной длиной выхода (lognormal, 64–512 токенов), `batch_size ∈ {8, 32}`, одинаковая модель `TinyLM` (эмбеддинг + 4 MLP-блока + lm_head), `torch.manual_seed(0)`. Аттеншн и KV-кэш абстрагированы намеренно: мерим не архитектуру, а **заполненность слотов** — сколько полезных токенов приносит каждый вызов модели.

**Что ожидать.** `pad_to_max` гоняет волну `max(out_lens)` шагов, поэтому слоты простаивают на коротких выходах (утилизация ~50 %). `continuous` добивает освободившиеся слоты из очереди — при том же числе реальных токенов вызовов модели обычно меньше. Ускорение по времени измерьте отдельно. Число сгенерированных токенов в обоих прогонах обязано совпасть (`sum(out_lens)`).

---

## Код

### `sched_sim.py`

```python
#!/usr/bin/env python3
"""Задание 08.1 — симулятор шедулера: static / continuous / chunked prefill.

Модель стоимости шага не привязана к железу: важны соотношения.
  PREFILL_MS_PER_TOKEN — compute-bound, ~50k токенов/с на шаг.
  DECODE_BASE_MS      — memory-bound полка: чтение весов на каждом шаге.
  DECODE_PER_SEQ_MS   — добавка за каждую активную последовательность.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional

PREFILL_MS_PER_TOKEN = 0.020
DECODE_BASE_MS = 0.40
DECODE_PER_SEQ_MS = 0.030
STEP_OVERHEAD_MS = 0.20

MAX_PROMPT = 4096
MAX_NEW = 384


@dataclass
class Req:
    rid: int
    arrival: float
    prompt_len: int
    out_len: int
    prefill_done: int = 0
    generated: int = 0
    first_tok: Optional[float] = None
    finish: Optional[float] = None


def step_cost(prefill_tokens: int, n_decode: int) -> float:
    c = STEP_OVERHEAD_MS + PREFILL_MS_PER_TOKEN * prefill_tokens
    if n_decode > 0:
        c += DECODE_BASE_MS + DECODE_PER_SEQ_MS * n_decode
    return c


# --------------------------------------------------------------------------- трафик
def make_traffic(rng: random.Random, rate_rps: float = 16.0, duration_s: float = 30.0):
    reqs, t, rid = [], 0.0, 0
    while True:
        t += rng.expovariate(rate_rps)
        if t >= duration_s:
            break
        p = int(min(MAX_PROMPT, max(64, rng.lognormvariate(math.log(700), 0.9))))
        o = int(min(MAX_NEW, max(16, rng.lognormvariate(math.log(110), 0.6))))
        reqs.append(Req(rid, t * 1000, p, o))
        rid += 1
    return reqs


# --------------------------------------------------------------------------- static
def sim_static(reqs, max_num_seqs, **_) -> float:
    """Набрали волну, выровняли промпты и выходы по максимуму, гоняем до конца."""
    t, i, n = 0.0, 0, len(reqs)
    while i < n:
        t = max(t, reqs[i].arrival)
        wave = []
        while i < n and len(wave) < max_num_seqs and reqs[i].arrival <= t:
            wave.append(reqs[i])
            i += 1
        pad_p = max(r.prompt_len for r in wave)
        pad_o = max(r.out_len for r in wave)

        t += step_cost(pad_p * len(wave), 0)      # префилл с паддингом
        for r in wave:
            r.first_tok = t                       # префилл отдаёт первый токен

        for _ in range(max(0, pad_o - 1)):        # слоты заняты до конца волны
            t += step_cost(0, len(wave))
        for r in wave:
            r.finish = r.first_tok + (r.out_len - 1) * step_cost(0, len(wave))
            r.generated = r.out_len
    return t


# ----------------------------------------------------------------------- continuous
def sim_continuous(reqs, max_num_seqs, max_num_batched_tokens, **_) -> float:
    """Декод всех активных + префилл новых целиком, в одном шаге."""
    t, i, n = 0.0, 0, len(reqs)
    waiting, running = deque(), []

    while i < n or waiting or running:
        if not waiting and not running:
            t = max(t, reqs[i].arrival)
        while i < n and reqs[i].arrival <= t:
            waiting.append(reqs[i])
            i += 1

        n_dec = len(running)
        budget = max_num_batched_tokens - n_dec
        new = []
        while waiting and len(running) + len(new) < max_num_seqs \
                and waiting[0].prompt_len <= budget:
            r = waiting.popleft()
            budget -= r.prompt_len
            new.append(r)
        if not new and not running and waiting:          # страховка от клинча
            new.append(waiting.popleft())

        t += step_cost(sum(r.prompt_len for r in new), n_dec)

        survivors = []
        for r in running:
            r.generated += 1
            if r.generated >= r.out_len:
                r.finish = t
            else:
                survivors.append(r)
        running = survivors

        for r in new:                                     # префилл = первый токен
            r.generated = 1
            r.first_tok = t
            if r.generated >= r.out_len:
                r.finish = t
            else:
                running.append(r)
    return t


# --------------------------------------------------------------------------- chunked
def sim_chunked(reqs, max_num_seqs, max_num_batched_tokens, chunk, **_) -> float:
    """Continuous + префилл кусками по chunk токенов, делит шаг с декодом."""
    t, i, n = 0.0, 0, len(reqs)
    waiting, running, prefilling = deque(), [], []

    while i < n or waiting or running or prefilling:
        if not waiting and not running and not prefilling:
            t = max(t, reqs[i].arrival)
        while i < n and reqs[i].arrival <= t:
            waiting.append(reqs[i])
            i += 1

        n_dec = len(running)
        budget = max_num_batched_tokens - n_dec
        while waiting and len(running) + len(prefilling) < max_num_seqs and budget > 0:
            prefilling.append(waiting.popleft())
        if not prefilling and not running and waiting:
            prefilling.append(waiting.popleft())

        used = 0
        for r in prefilling:
            if budget <= 0:
                break
            take = min(chunk, r.prompt_len - r.prefill_done, budget)
            if take <= 0:
                continue
            r.prefill_done += take
            used += take
            budget -= take

        t += step_cost(used, n_dec)

        survivors = []
        for r in running:
            r.generated += 1
            if r.generated >= r.out_len:
                r.finish = t
            else:
                survivors.append(r)
        running = survivors

        still = []
        for r in prefilling:
            if r.prefill_done >= r.prompt_len:            # префилл домолчан
                r.generated = 1
                r.first_tok = t
                if r.generated >= r.out_len:
                    r.finish = t
                else:
                    running.append(r)
            else:
                still.append(r)
        prefilling = still
    return t


# --------------------------------------------------------------------------- метрики
def pctl(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] if lo == hi else xs[lo] * (hi - k) + xs[hi] * (k - lo)


def simulate(policy, requests, *, max_num_seqs=32, max_num_batched_tokens=8192, chunk=512):
    fn = {"static": sim_static, "continuous": sim_continuous, "chunked": sim_chunked}[policy]
    wall = fn(requests, max_num_seqs=max_num_seqs,
              max_num_batched_tokens=max_num_batched_tokens, chunk=chunk)
    return requests, wall


def report(reqs, wall_ms):
    ttft = [r.first_tok - r.arrival for r in reqs]
    tpot = [(r.finish - r.first_tok) / (r.out_len - 1) for r in reqs if r.out_len > 1]
    out_tokens = sum(r.out_len for r in reqs)
    return {
        "ttft_p50": pctl(ttft, 0.50), "ttft_p95": pctl(ttft, 0.95),
        "tpot_p50": pctl(tpot, 0.50), "tpot_p95": pctl(tpot, 0.95),
        "tok_s": out_tokens / wall_ms * 1000.0, "wall_s": wall_ms / 1000.0,
    }


def main():
    rng = random.Random(1234)
    base = make_traffic(rng)
    print(f"трафик: {len(base)} запросов, Пуассон 16 rps, окно 30 с")
    print(f"промпт ~ {sum(r.prompt_len for r in base) / len(base):.0f} ток., "
          f"выход ~ {sum(r.out_len for r in base) / len(base):.0f} ток.\n")

    cfg = dict(max_num_seqs=32, max_num_batched_tokens=8192, chunk=512)
    policies = (("static", sim_static),
                ("continuous", sim_continuous),
                ("chunked", sim_chunked))

    rows = []
    for name, fn in policies:
        reqs = [Req(r.rid, r.arrival, r.prompt_len, r.out_len) for r in base]
        reqs, wall = simulate(name, reqs, **cfg)
        assert all(r.generated == r.out_len for r in reqs)
        assert all(r.finish is not None for r in reqs), f"{name}: потеряли запрос"
        rows.append((name, report(reqs, wall)))

    hdr = (f"{'политика':<12}{'TTFT p50':>10}{'TTFT p95':>10}"
           f"{'TPOT p50':>10}{'TPOT p95':>10}{'tok/s':>10}{'wall, s':>10}")
    print(hdr)
    print("-" * len(hdr))
    for name, m in rows:
        print(f"{name:<12}{m['ttft_p50']:>10.0f}{m['ttft_p95']:>10.0f}"
              f"{m['tpot_p50']:>10.1f}{m['tpot_p95']:>10.1f}"
              f"{m['tok_s']:>10.0f}{m['wall_s']:>10.1f}")


if __name__ == "__main__":
    main()
```

### `cont_batch.py`

```python
#!/usr/bin/env python3
"""Задание 08.2 — pad-to-max против continuous stepping, замер tok/s.

Модель — заглушка: эмбеддинг + N MLP-блоков + lm_head. Аттеншн и KV-кэш
абстрагированы намеренно: мерим механику шага — сколько слотов в батче
занято полезной работой на каждом вызове модели.
"""
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB, D, N_LAYER = 4096, 256, 4


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc3 = nn.Linear(d, d)

    def forward(self, h):
        h = h + self.fc2(F.gelu(self.fc1(self.ln1(h))))
        return h + self.fc3(self.ln2(h))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.blocks = nn.ModuleList([Block(D) for _ in range(N_LAYER)])
        self.head = nn.Linear(D, VOCAB, bias=False)

    def forward(self, idx):                      # [B, T] -> [B, T, V]
        h = self.emb(idx)
        for b in self.blocks:
            h = b(h)
        return self.head(h)


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def bench_pad_to_max(model, out_lens, batch_size, prefill_len=64):
    """Волнами по batch_size: волна живёт max(out_lens) шагов, слоты не отдаются."""
    total, steps = 0, 0
    t0 = time.perf_counter()
    for s in range(0, len(out_lens), batch_size):
        wave = out_lens[s:s + batch_size]
        b = len(wave)
        model(torch.zeros(b, prefill_len, dtype=torch.long, device=DEV))
        tok = torch.zeros(b, 1, dtype=torch.long, device=DEV)
        for _ in range(max(wave)):
            model(tok)
        steps += 1 + max(wave)
        total += sum(wave)
    sync()
    return total, time.perf_counter() - t0, steps


@torch.no_grad()
def bench_continuous(model, out_lens, batch_size, prefill_len=64):
    """Слот освободился — сразу занимаем следующим запросом из очереди."""
    pending = list(out_lens)
    active = []                                  # [out_len, generated]
    total, steps = 0, 0
    t0 = time.perf_counter()
    while pending or active:
        new = []
        while pending and len(active) + len(new) < batch_size:
            new.append(pending.pop(0))
        if new:
            model(torch.zeros(len(new), prefill_len, dtype=torch.long, device=DEV))
            steps += 1
            active.extend([o, 0] for o in new)

        n = len(active)
        model(torch.zeros(n, 1, dtype=torch.long, device=DEV))
        steps += 1
        total += n

        nxt = []
        for o, d in active:
            d += 1
            if d < o:
                nxt.append([o, d])
        active = nxt
    sync()
    return total, time.perf_counter() - t0, steps


def bench(policy, out_lens, batch_size):
    model = TinyLM().to(DEV).eval()
    sync()
    fn = {"pad_to_max": bench_pad_to_max, "continuous": bench_continuous}[policy]
    return fn(model, out_lens, batch_size)


def main():
    torch.manual_seed(0)
    rng = random.Random(7)
    model = TinyLM().to(DEV).eval()
    out_lens = [int(min(512, max(64, rng.lognormvariate(math.log(180), 0.5))))
                for _ in range(64)]

    for _ in range(3):                           # прогрев
        model(torch.zeros(8, 64, dtype=torch.long, device=DEV))
    sync()

    print(f"устройство: {DEV}, запросов: {len(out_lens)}, "
          f"суммарно выходных токенов: {sum(out_lens)}\n")

    for bs in (8, 32):
        res = {}
        for name, fn in (("pad-to-max", bench_pad_to_max),
                         ("continuous", bench_continuous)):
            tok, dt, steps = fn(model, out_lens, bs)
            assert tok == sum(out_lens), "потеряли токены"
            res[name] = dt
            print(f"batch={bs:<3}{name:<13}токенов {tok:>6}  шагов {steps:>5}  "
                  f"{dt:>6.2f} с  {tok / dt:>8.0f} tok/s")
        print(f"{'':<9}ускорение continuous: ×{res['pad-to-max'] / res['continuous']:.2f}\n")


if __name__ == "__main__":
    main()
```

---

## Как проверить

```bash
python sched_sim.py
python cont_batch.py
```

Ожидаемый вывод симулятора (детерминирован при `seed=1234`, но сверяйте порядок величин, а не цифры — они зависят от констант модели стоимости):

```
трафик: 429 запросов, Пуассон 16 rps, окно 30 с
промпт ~ 1051 ток., выход ~ 129 ток.

политика      TTFT p50  TTFT p95  TPOT p50  TPOT p95     tok/s   wall, s
------------------------------------------------------------------------
static            5114      9459       1.6       1.6      1405      39.4
continuous          21        88       0.9       2.3      1834      30.2
chunked             23        98       0.9       2.2      1833      30.2
```

Все задержки в миллисекундах. На этой трассе дробление префилла немного снижает TPOT p95, но повышает TTFT p95. Меняя `chunk`, сравните обе величины. При смене seed заново сравните политики на общей трассе.

### Чеклист проверки

- [ ] Все запросы закончились, число выданных токенов совпадает с заданным.
- [ ] `wall` не меньше времени последнего прихода; `tok/s × wall` даёт сумму длин выходов с учётом округления.
- [ ] В `cont_batch.py` обе политики при каждом размере батча обрабатывают одинаковое число полезных токенов. Сравните отдельно число вызовов и время.

## Сводка

- Статический батчинг платит за простоту паддингом: слоты простаивают, пока самый длинный запрос в батче не закончит генерацию, — отсюда высокая TTFT и низкая утилизация.
- Continuous batching превращает батч в очередь на уровне итерации: освободившийся слот сразу занимает новый запрос, и пропускная способность растёт в разы при том же железе.
- Вставка префилла удлиняет отдельный межтокенный интервал. Смотрите и на интервалы, и на TTFT новых клиентов.
- Из бюджета шага сначала вычитайте декод. Чем меньше осталось на промпт, тем больше шагов до первого токена.
- Записывайте версию движка и фактические параметры планировщика.
- Метрики надо мерить по потоку: TTFT от приёма запроса до первого токена, TPOT — по межтокенным интервалам, tok/s — по фактически сгенерированным токенам, а не по размеру батча.
- Симулятор с детерминированным seed — дешёвый способ поймать регрессии планировщика до запуска на GPU; реальные замеры нужны для калибровки констант стоимости.


---
