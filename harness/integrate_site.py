# Интеграция курса LLM Inference Systems в hermes-site.
# Пишет content/courses/llm-inference/*.md + _course.json, копирует иллюстрации.
# Запуск ПОСЛЕ того, как модули сгенерированы и проверены.
import argparse
import os, re, shutil

COURSE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CID = "llm-inference"

import json
from pathlib import Path

CHAPTERS = json.loads((Path(COURSE) / 'specs/chapters.json').read_text(encoding='utf-8'))
ALT = {
    "26-session-cost": "Стоимость продолжения, сжатия и передачи при разном числе ходов",
    "27-inference-clinic": "Поздний старт и пауза при одном времени завершения",
    "00-intro": "Три пути инференса: веса модели расходятся в MLX, CUDA и CPU-GGUF стеки",
    "01-tensors": "Токен проходит через все веса модели к логитам и следующему токену",
    "02-attention": "Q ищет по ключам, GQA режет KV-кэш в четыре раза",
    "03-sampling": "Цикл генерации: токенизатор, forward, сэмплер, снова токенизатор",
    "04-kv-cache": "Промпт префиллится разом, декоды аппендятся в KV-кэш по токену",
    "05-quantization": "fp16 веса квантуются группами по 64 и де-квантуются на лету",
    "06-kernels": "Данные идут из DRAM через L2 и SIMD к регистрам",
    "07-fused": "Q, K, V идут блоками через online softmax без материализации n на n матрицы",
    "08-batching": "Шедулер микширует декоды и куски префилла, запросы входят и выходят на каждом шаге",
    "09-paged-kv": "Логические блоки через block table указывают на пул физических страниц",
    "10-distributed": "Три параллелизма сходятся в один логический forward",
    "11-serving": "Клиент по SSE получает токены, движок отдаёт метрики под SLO",
    "12-final": "Все модули курса сходятся в один работающий сервис с метриками",
    "13-kv-handoff": "Prefill-кластер передаёт сжатый KV-кэш decode-кластеру по RDMA вместо повторного префилла",
    "14-sparse-attention": "Запрос читает выбранные блоки истории: top-k блоков вместо всех 128",
    "15-self-speculative": "Урезанный проход драфтит, полный проход батч-верифицирует n+1 позиций",
    "16-measure": "Один прогон против N прогонов с ДИ: эффект значим только вне интервала",
    "17-unified-hybrid": "Unified memory, горячие эксперты и KV-хэндофф между большой памятью и быстрой GPU",
    "18-agent-capacity": "Четыре попытки за 30 секунд: только A завершена вовремя и правильно",
    "19-looped-depth": "Три посещения общего слоя с отдельной историей для каждого",
    "20-hybrid-state": "Три части снимка должны соответствовать одной позиции",
    "21-kv-compression": "Ошибка после кодирования проходит через оценки внимания и взвешенную сумму",
    "22-cache-tiers": "Варианты восстановления одного блока из разных уровней памяти",
    "23-prefill-transfer": "Сравнение времени передачи с временем пересчёта",
    "24-agent-routing": "Два маршрута продолжения задачи с учётом очереди",
    "25-upstream": "Проверка результата до сравнения времени исполнения"
}
MODULES = [(*entry, ALT[entry[0]]) for entry in CHAPTERS]

def fm_str(s):
    return '"' + s.replace('"', '\\"') + '"'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--site', required=True, help='Local export directory')
    SITE = os.path.abspath(parser.parse_args().site)
    sources = sorted(f[:-3] for f in os.listdir(os.path.join(COURSE, 'modules')) if f.endswith('.md'))
    if sources != [m[0] for m in MODULES]:
        raise ValueError('modules and navigation disagree')
    # 1) курс-каталог сайта
    cdir = os.path.join(SITE, "content", "courses", CID)
    os.makedirs(cdir, exist_ok=True)
    # 2) иллюстрации
    for slug, *_ in MODULES:
        src = os.path.join(COURSE, "illustrations", "m" + slug + ".svg")
        dst = os.path.join(SITE, "public", "courses", CID, "images", "m" + slug + ".svg")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
    print("иллюстрации скопированы")
    # 3) главы
    for i, (slug, title, summary, alt) in enumerate(MODULES):
        body = open(os.path.join(COURSE, "modules", slug + ".md"), encoding="utf-8").read().strip()
        # Источники модулей могут содержать собственный frontmatter. Он не должен
        # попадать в тело: интегратор формирует единственный frontmatter ниже.
        body = re.sub(r"\A---\s*\n.*?\n---\s*\n*", "", body, count=1, flags=re.S).strip()
        # Относительные ссылки GitHub на сайте ведут на страницы, а не на Markdown.
        for target in sources:
            body = body.replace(f']({target}.md)', f'](/courses/{CID}/{target}/)')
        img = f"![{alt}](/courses/{CID}/images/m{slug}.svg)"
        paras = body.split("\n\n")
        if len(paras) > 2:
            body = "\n\n".join(paras[:2] + [img] + paras[2:])
        else:
            body += "\n\n" + img
        nav = ["[Хаб курса](/courses/llm-inference/)"]
        if i > 0:
            nav.append(f"[Предыдущий: {MODULES[i-1][1]}](/courses/llm-inference/{MODULES[i-1][0]}/)")
        if i < len(MODULES) - 1:
            nav.append(f"[Следующий: {MODULES[i+1][1]}](/courses/llm-inference/{MODULES[i+1][0]}/)")
        body += "\n\n---\n\n**Навигация по курсу:** " + " · ".join(nav) + "\n"
        fm = f"""---
chapter: {i}
slug: {slug}
title: {fm_str("Модуль %02d: %s" % (i, title))}
summary: {fm_str(summary)}
---

"""
        open(os.path.join(cdir, slug + ".md"), "w", encoding="utf-8", newline="\n").write(fm + body + "\n")
        print("written", slug, len(body.split()), "слов")
    # _course.json
    shutil.copyfile(os.path.join(COURSE, '_course.json'), os.path.join(cdir, '_course.json'))
    print('done')

if __name__ == '__main__':
    main()
