# Часть Иры · Гибрид, E1 и E3

Используются общий корпус и BM25 Кости, lead FlatIP и таблица ID Андрея. Общие типы и описание экспериментов в `implementation.md` сохранены.

## Код

- `ranking/rrf.py` — сумма `1 / (60 + rank)`, один вклад статьи от каждого списка, разрешение ничьих по строковому `doc_id`.
- `pipeline.py` — передача поисковых функций и режимы BM25, dense, гибрид; режимы запросов raw, clean, multi и контроль raw_deep.
- `text/query.py` — фиксированные правила clean и relaxed. Цитаты, регистр имён и отрицания сохраняются. Совпадающие после нормализации пробелов варианты выполняются один раз.
- `evaluation/runner.py` — прежние `query_id`, `candidates`, `ms` и дополнительные варианты, выдачи веток до RRF, ранги общего пула и фактические размеры пулов. Контракт вызова runner сохранён.
- `tests/test_hybrid.py` — формула RRF, ничьи и строковые ID, защита цитат и отрицаний, контроль бюджета кандидатов, интеграция на фикстуре и совместимость трасс.
- `notebooks/04_hybrid.ipynb`, `run_ira.py`, `report_ira.py` — запуск и анализ E1/E3. Каждый режим измеряется в отдельном процессе после прогрева. Эмбеддинги и выдачи записываются для анализа; замеры выполняются с отключённым кэшем готовых ответов.

Для Windows добавлен замер пикового working set через `psutil`; на Unix остаётся `resource`. В dev-зависимостях есть ядро для ноутбука.

## Запуск

Из корня проекта в установленном окружении:

```bash
python -m pytest -q
python notebooks/run_ira.py --root storage/pilot --output storage/runs/ira/pilot --experiment e1
python notebooks/run_ira.py --root storage/full_500k_v1 --output storage/runs/ira/full_500k_v1 --experiment e1
python notebooks/run_ira.py --root storage/pilot --output storage/runs/ira/pilot --experiment e3
python notebooks/run_ira.py --root storage/full_500k_v1 --output storage/runs/ira/full_500k_v1 --experiment e3
python notebooks/report_ira.py
```

Завершённые измерения переиспользуются при совпадении корпуса, кода и параметров. Для нового замера укажите новую папку output. Прогоны используют dev3; финальный test остаётся в E6.

## Подключение пайплайна

```python
from contextlib import closing

from tot_search.contracts import Variant
from tot_search.pipeline import Pipeline
from tot_search.retrieval.bm25 import BM25
from tot_search.retrieval.dense import DenseRetriever

root = "storage/full_500k_v1"
with closing(BM25(root, max_df=0.03)) as bm25:
    dense = DenseRetriever(root, n_threads=4, device="cpu")
    engine = Pipeline(bm25.retrieve, dense.retrieve, mode="hybrid", query_mode="raw")
    hits = engine.retrieve(Variant("raw", "raw", "a British television series"), k=100)
```

Для выбранного по полному dev3 режима запросов используйте `query_mode` из `configs/ira_hybrid.json`. Готовый пайплайн можно передать в общий `run(root, engine.retrieve, output, config=...)`.

## Артефакты для Лизы и Даши

- RRF top-100 пилота: `storage/runs/ira/pilot/e1/hybrid/pool.json`.
- RRF top-100 полного среза: `storage/runs/ira/full_500k_v1/e1/hybrid/pool.json`.
- В каждом пуле: `version`, `id_sha256`, `config`, `split`, `k` и словарь `runs`, где ключ — `query_id`, значение — список строковых `doc_id`.
- В папках прогонов: `run.jsonl`, `trace.jsonl`, `metrics.json`, `variants.jsonl`; у dense и гибрида также `query_vectors.npy/json`. Записанные эмбеддинги привязаны к текстам в JSON.
- Сводные таблицы и выводы: `reports/e1.md`, `reports/e3.md`; машинные результаты — `reports/e1_results.json`, `reports/e3_results.json`.
- Конфиг выбранного гибрида: `configs/ira_hybrid.json`. Пример полной трассы: `reports/ira_trace_sample.json`.

Корпус, индексы и полные выдачи находятся в игнорируемой папке `storage/`. Срезы и результаты пилота и 500k передаются раздельно.

## Дополнительный E3 follow-up

`notebooks/run_e3_followup.py` сравнивает глубины 100, 200, 300 и адаптивный raw_deep. Качество пересчитывается по префиксам реальных top-300 веток; задержка измеряется отдельными поисковыми прогонами. На полном dev3 выбран fixed_300: MRR@10 = 0.4014, Success@100 = 0.7537 против 0.3834 и 0.7351 у raw_deep.

Затем сравниваются control, LLM rewrite и ограниченный HyDE на выбранной глубине. BM25 всегда получает исходный текст, меняется только текст MiniLM. `text/llm.py` содержит промпты и сохранение ответов без API-ключа. `evaluation/llm_queries.py` считает новые и потерянные правильные кандидаты до RRF и в top-100, включая отдельную группу из 115 пропусков E1.

По выбору пользователя генерация идёт локальной Qwen2.5-1.5B-Instruct Q4_K_M через llama.cpp, CPU, 4 потока, temperature=0. Промпты: `notebooks/prompts/e3_llm.md`. Сохраняются исходные ответы и ограниченные 80 словами входы MiniLM. Прогон качества читает замороженный JSONL; время сервиса с живой генерацией измеряется отдельно.

Таблицы, команды и статус: `reports/e3_followup.md`, машинные результаты — `reports/e3_followup_results.json`. Веса RRF, общие контракты и `implementation.md` не менялись; test/E6 не используются.
