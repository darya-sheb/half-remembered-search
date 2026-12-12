# Half Remembered Search · Быстрый старт

**Корпус и индексы в Git не пушим.** Каждый участник один раз собирает их в `storage/`. Для проверки кода без скачивания данных в проекте есть 30 статей в `data/fixture`.

## 1. Установка

Нужны Python 3.11+, SQLite с FTS5 и `curl`. На Windows запускайте команды в WSL.

```bash
git clone https://github.com/darya-sheb/half-remembered-search.git
cd half-remembered-search
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

В новом терминале достаточно перейти в корень проекта и выполнить `source .venv/bin/activate`. В ноутбуке выберите ядро из `.venv`.

<a id="data"></a>
## 2. Скачать данные и собрать срезы

Загрузка занимает около 9,2 ГБ. Для сборки оставьте 15–20 ГБ свободного места. Пилот формируется из полного среза, поэтому порядок команд важен.

```bash
tot download storage/raw
tot prepare storage/raw storage/full_500k_v1 --seed 42
tot pilot storage/full_500k_v1 storage/pilot --size 10000
tot validate storage/full_500k_v1
tot validate storage/pilot
```

Одинаковые исходники и `seed=42` дают всем один набор статей. Обе проверки должны показать `coverage = 1.0`. Состав срезов можно сверить по [хешам E0](reports/e0.md).

### Как связаны статьи и запросы

**Путь к срезу определяет, среди каких статей ищем. Поле `split` определяет, какие запросы оцениваем.** В таблице указано число запросов каждого сплита.

| Срез (`root`) | Статьи | `dev3` | `test` | Для чего |
|---|---:|---:|---:|---|
| `data/fixture` | 30 | 6 | — | Проверка кода |
| `storage/pilot` | 10 000 | 536 | — | Быстрые эксперименты |
| `storage/full_500k_v1` | 500 000 | 536 | 622 | Сравнение методов и финальная оценка |

Пилот — подмножество полного корпуса. На обоих срезах **одни и те же 536 запросов dev3 и все правильные ответы**. Меняется число фоновых статей. В фикстуре только 6 из этих запросов со своими ответами.

В каждом `<root>/corpus/` лежат три связанные таблицы. Отдельных папок для `dev3` и `test` нет.

| Файл | Что в нём |
|---|---|
| `queries.parquet` | Запросы с полями `query_id`, `split`, `text` |
| `qrels.parquet` | Связь `query_id → doc_id`. Ответ правильный, если `relevance > 0` |
| `docs.parquet` | Статья с этим `doc_id`, её заголовок, ссылка и текст |

`load_split(root)` по умолчанию выбирает `dev3` и возвращает запросы и их правильные ответы. Для настройки используем только `dev3`. Вызов `load_split("storage/full_500k_v1", "test")` оставляем до фиксации итоговых конфигураций.

## 3. Посмотреть запрос, правильный ответ и статью

Запустите из корня проекта. Если рабочая папка ноутбука — `notebooks/`, добавьте `../` перед путём к срезу. Индекс BM25 здесь не нужен.

```python
from tot_search.data.corpus import iter_docs, load_split

root = "storage/pilot"
queries, gold = load_split(root, "dev3")
q = queries[0]
print(q.query_id, q.text)
print(gold[q.query_id])

doc = next(d for d in iter_docs(root) if d.doc_id in gold[q.query_id])
print(doc.title, doc.url, doc.text[:500])
```

`gold[q.query_id]` — множество строковых ID правильных статей. Используйте его для проверки выдачи. В поиск передавайте только текст запроса. `iter_docs(root)` читает статьи последовательно, первую можно получить через `next(iter_docs(root))`.

## 4. Поиск и оценка BM25

Индекс собирается один раз для каждого нужного среза. Для 500 000 статей замените `storage/pilot` на `storage/full_500k_v1` во всех трёх командах, а `pilot-01` на `full-01`.

```bash
tot build storage/pilot
tot search storage/pilot "a movie about dreams within dreams" --max-df 0.03
tot evaluate storage/pilot storage/runs/pilot-01 --max-df 0.03
```

Для каждого прогона укажите новую папку в `storage/runs/`. В ней появятся выдача `run.jsonl`, задержки `trace.jsonl` и метрики `metrics.json`. Порог `0.03` совпадает с замерами E0.

<a id="roles"></a>
## 5. Подключить свой метод

Код пишем в `src/tot_search/`, эксперименты — в `notebooks/`. Задачи распределены в [PLAN.md](PLAN.md).

- Реализуйте `retrieve(variant, k)`, возвращающий до `k` уникальных статей в порядке ранга.
- Используйте [Variant и Hit](src/tot_search/contracts.py). Ранги начинаются с 1. В `Hit.doc_id` передавайте строковый ID статьи из корпуса.
- Передайте функцию в [общий runner](src/tot_search/evaluation/runner.py) для оценки на dev3.

```python
from tot_search.evaluation.runner import run

stats = run("storage/pilot", retrieve, "storage/runs/my-method-01")
print(stats)
```

[Пример ноутбука](notebooks/01_corpus.ipynb) · [Описание API и метрик](README.md) · [Полное ТЗ](implementation.md)
