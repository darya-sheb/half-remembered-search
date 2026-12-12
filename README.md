# Half Remembered Search

[Руководство для команды — установка, данные и разработка своего модуля](TEAM.md)

Поиск статей Википедии по неточному описанию на английском. Общий пакет и эксперимент E0 из [плана](implementation.md).

## Запуск без скачивания корпуса

Нужны Python 3.11+ и SQLite с FTS5. Все команды выполняются из корня проекта.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
tot validate data/fixture
tot build data/fixture
tot search data/fixture 'actress who played in a British television series'
tot evaluate data/fixture storage/runs/fixture-01
```

В Git лежат 30 полных статей, 6 запросов dev3 и разметка. Для быстрой проверки взяты первые 26 000 ID TREC, из них все ответы dev3 и 24 фоновые статьи по SHA-256. Результат на фикстуре показывает, что модули работают вместе. Для сравнения методов используйте один и тот же срез и запросы dev3.

## Общие данные

Если срез уже собран, скопируйте папку с нужной версией из общего хранилища. Для подготовки текстов достаточно `corpus/`, для BM25 нужна ещё `database/`. Вместо `storage/pilot` в команды и функции можно передать абсолютный путь. Большие файлы и выдачи исключены из Git.

| Путь | Статьи | Запросы |
| --- | ---: | --- |
| `data/fixture` | 30 | 6 dev3 |
| `storage/pilot` | 10 000 | 536 dev3 |
| `storage/full_500k_v1` | 500 000 | 536 dev3, 622 test |

Пересборка с нуля требует curl и доступа к Zenodo. Исходные файлы занимают около 9,2 ГБ. Загрузка поддерживает продолжение и проверяет MD5. Для другого seed или состава создайте новую версию папки.

```bash
tot download storage/raw
tot prepare storage/raw storage/full_500k_v1 --seed 42
tot pilot storage/full_500k_v1 storage/pilot --size 10000
tot build storage/pilot
tot build storage/full_500k_v1
```

Используем [TREC ToT 2025](https://trec-tot.github.io/guidelines) и [снимок Википедии на Zenodo](https://zenodo.org/records/15356599). Сохраняем все положительные ответы dev3 и test в полном срезе. Остальные статьи выбираем по наименьшему SHA-256 от строки `42:{doc_id}`. На пилоте повторяем отбор из полного среза, обязательны только ответы dev3. Оценка условна на наличии правильных страниц в срезе. Сравнивать её напрямую с поиском по всей Википедии нельзя.

В каждом `corpus/` лежат `docs.parquet`, `queries.parquet`, `qrels.parquet` и `manifest.json`. Идентификаторы строковые. Хеш среза считается по отсортированным строковым ID через перевод строки без завершающего перевода. `tot validate` проверяет уникальность ID, наличие ответов, количество записей, хеш и статистику длин. Параметры сборки индекса сохраняются в `database/bm25.json` рядом с `bm25.sqlite`.

## Python API

```python
from contextlib import closing
from pathlib import Path

from tot_search.contracts import Variant
from tot_search.data.corpus import iter_docs, load_split
from tot_search.evaluation.metrics import evaluate
from tot_search.evaluation.runner import run
from tot_search.retrieval.bm25 import BM25

root = Path("data/fixture")
doc = next(iter_docs(root))
queries, gold = load_split(root, "dev3")
query = queries[0]

with closing(BM25(root)) as engine:
    hits = engine.retrieve(Variant("raw", "raw", query.text), k=100)
    print(engine.page(hits[0].doc_id))
    ids = [hit.doc_id for hit in hits]
    print(evaluate({query.query_id: gold[query.query_id]}, {query.query_id: ids}))
    print(run(root, engine.retrieve, "storage/runs/python-01"))
```

- `iter_docs` читает статьи батчами. Поля `Doc` — `doc_id, title, url, text`. Для чтения одних ID есть `iter_ids`.
- `load_split` возвращает список `Query(query_id, split, text)` и словарь `query_id → set[doc_id]` для положительных qrels.
- `retrieve(variant, k)` возвращает упорядоченные `Hit(doc_id, rank, score, source, variant_id)`. Ранги начинаются с 1. SQLite сортирует по возрастанию bm25(), затем по строковому doc_id. В Hit знак меняется, больший score лучше. Заголовок и ссылка доступны через `page(doc_id)`.
- `evaluate(gold, runs)` принимает выдачи в виде словаря `query_id → список doc_id`. Отсутствующая выдача даёт ноль, повторяющиеся статьи считаются ошибкой. Для ANN используйте `ann_recall(exact, approx, k=100)` с ID векторов.
- `run(root, retrieve, output, split="dev3", config=None)` принимает любую функцию поиска с указанным контрактом. Передайте параметры своего метода в config. Папка прогона должна быть новой.

## Замеры

```bash
tot validate storage/pilot
tot evaluate storage/pilot storage/runs/pilot-01 --max-df 0.03
tot evaluate storage/full_500k_v1 storage/runs/full-01 --max-df 0.03
```

BM25 индексирует заголовок и весь текст с токенизатором unicode61. В запросе объединяем уникальные слова через OR, каждое слово экранируем. По умолчанию учитываем все слова. Опционально `--max-df 0.03` пропускает слова, встречающиеся более чем в 3% статей и минимум в 10 статьях. Если отфильтрованы все слова, используем исходный список. Применяйте одинаковый порог при сравнении вариантов.

По умолчанию оценка идёт на dev3. Для финального замера после фиксации конфигураций добавьте `--split test` на полном срезе. Один процесс на прогон. После одного прогревочного запроса измеряем вызов retrieve до top-100, без кеша готовых ответов. В `run.jsonl` одна строка на результат, в `trace.jsonl` одна строка на запрос с задержкой и числом кандидатов. В `metrics.json` лежат MRR@10, Success@10/100, p50, p95, пик RSS и параметры. Размеры в десятичных МБ.

Для продолжения работы предусмотрены `src/tot_search/text/`, `retrieval/`, `ranking/`, `evaluation/`, `configs/`, `notebooks/`. Чанки и индексы храните рядом с корпусом в `chunks/` и `vector_storage/{lead,recursive}/`.

[Замеры E0 и хеши срезов](reports/e0.md) · [Ноутбук для проверки корпуса](notebooks/01_corpus.ipynb)
