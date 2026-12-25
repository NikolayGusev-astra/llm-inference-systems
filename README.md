# LLM Inference Systems

Практический курс по системам инференса LLM: от matmul и attention до KV-кэша, квантизации, continuous batching, распределённого инференса и unified-memory нод.

## Структура

```text
llm-inference-systems/
  modules/       28 глав курса, Markdown
  illustrations/ SVG-диаграммы глав
  papers/        конспекты и первичные источники
  outlines/      планы модулей
  specs/         спецификации и контракты
  reviews/       аудиты актуальности
```

Сайт курса: https://hermes-agent.ru/courses/llm-inference/

## Как проходить

Начни с [выбора движка](modules/00-intro.md). Если уже умеешь запускать модель, переходи к [измерению полезной ёмкости](modules/18-agent-capacity.md) и практикуму ниже.

## Версия 1.5.0: почему агент заставляет ждать

Если текст появляется рывками, начни с [конкуренции за шаг генерации](modules/08-batching.md). Если агент повторно читает историю, сопоставь [границу восстановления](modules/09-paged-kv.md) с [проверкой на токенах](modules/11-serving.md) (`python3 labs/11-prefix.py`). Отдельно оцени [размер ответа инструмента](modules/18-agent-capacity.md) и [нагрузку после выбора узла](modules/24-agent-routing.md).

## Практикум: что стоит продолжить ответ

Агент прервался на вызов инструмента. Что сохранить до его возвращения, куда отправить следующий запрос и как убедиться, что ответ не испортился? Возьми один вопрос или пройди весь путь. Для этих девяти опытов достаточно Python 3.11 или новее. Веса, GPU и подключение к сети не нужны. Команды запускай из корня репозитория.

| Модуль | Практика |
|---|---|
| [19. Общие веса, разные состояния](modules/19-looped-depth.md) | `python3 labs/19-looped-depth.py` |
| [20. Как возобновить гибридную модель](modules/20-hybrid-state.md) | `python3 labs/20-hybrid-state.py` |
| [21. Сжатие KV: какую ошибку мы покупаем](modules/21-kv-compression.md) | `python3 labs/21-kv-compression.py` |
| [22. Где хранить историю между запросами](modules/22-cache-tiers.md) | `python3 labs/22-cache-tiers.py` |
| [23. Передать KV или повторить prefill](modules/23-prefill-transfer.md) | `python3 labs/23-prefill-transfer.py` |
| [24. Куда вернуть агента после вызова инструмента](modules/24-agent-routing.md) | `python3 labs/24-agent-routing.py` |
| [25. От профиля движка до проверяемого PR](modules/25-upstream.md) | `python3 labs/25-upstream.py` |
| [26. Цена длинной сессии](modules/26-session-cost.md) | `python3 labs/26-session-cost.py` |
| [27. Диагностика инференса](modules/27-inference-clinic.md) | `python3 labs/27-inference-clinic.py` |

Входные данные учебные. Не переноси время работы примера на свой сервер. Сначала проверь правильность продолжения, затем сравни полное время до ответа на одинаковой нагрузке.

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
