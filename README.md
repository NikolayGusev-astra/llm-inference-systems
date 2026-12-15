# LLM Inference Systems

Практический курс по системам инференса LLM: от matmul и attention до KV-кэша, квантизации, continuous batching, распределённого инференса и unified-memory нод.

## Структура

```text
llm-inference-systems/
  modules/       19 глав курса, Markdown
  illustrations/ SVG-диаграммы глав
  papers/        конспекты и первичные источники
  outlines/      планы модулей
  specs/         спецификации и контракты
  reviews/       аудиты актуальности
```

Сайт курса: https://hermes-agent.ru/courses/llm-inference/

## Как проходить

Идите по модулям от `00-intro.md` до `18-agent-capacity.md`. В каждом модуле есть формулы, runnable-код или лабораторная и критерии проверки.

## Версия 1.3.0: от токенизатора до очереди

Разборы oMLX: [служебные токены](modules/03-sampling.md), [вытеснение блоков](modules/09-paged-kv.md), [ошибка фоновой записи](modules/12-final.md) и [перенос KV](modules/13-kv-handoff.md). Как читать результаты исследований: [методика измерений](modules/16-measure.md). Подробности в [истории изменений](CHANGELOG.md).

## Версия 1.2.0: полезная ёмкость

[Модуль 18](modules/18-agent-capacity.md) можно пройти отдельно без GPU. Пример содержит учебные данные, а не телеметрию сервера. Из корня репозитория:

```sh
python3 labs/capacity.py labs/example.json
python3 -m unittest discover -s labs
```

Сборка материалов для сайта: `python3 harness/integrate_site.py --site /путь/к/отдельному/каталогу`. Команда экспортирует Markdown и рисунки, не публикует и не меняет хостинг. При переносе в портал проверьте отдельно список курсов и страницу курса.

## Обновления

Инструкция подписки находится в корне репозитория: [SUBSCRIBE.md](./SUBSCRIBE.md).
История изменений курса: [CHANGELOG.md](./CHANGELOG.md).