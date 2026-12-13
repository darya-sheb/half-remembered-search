# Half Remembered Search · Быстрый старт

Для проверки кода без скачивания корпуса есть 30 статей в `data/fixture`.

<a id="setup"></a>
## 1. Установка и проверка на фикстуре

Нужны Python 3.11+ и SQLite с FTS5. Для скачивания корпуса понадобится `curl`. На Windows можно использовать PowerShell или WSL.

```bash
git clone https://github.com/darya-sheb/half-remembered-search.git
cd half-remembered-search
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

В PowerShell после клонирования и перехода в папку проекта:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
python -m pytest -q
```

В новом терминале перейдите в корень проекта и активируйте окружение: `source .venv/bin/activate` в bash или `.\.venv\Scripts\Activate.ps1` в PowerShell. В ноутбуке выберите ядро из `.venv`.

Проверка поиска и оценки на фикстуре.

```bash
tot validate data/fixture
tot build data/fixture
tot search data/fixture 'actress who played in a British television series'
tot evaluate data/fixture storage/runs/fixture-01
```

<a id="data"></a>
## 2. Получить данные и собрать срезы

Если срез уже собран, скопируйте папку с нужной версией из общего хранилища и сверьте хеш с [E0](reports/e0.md). Для подготовки текстов достаточно `corpus/`, для BM25 нужна ещё `database/`. В команды и функции можно передать абсолютный путь к срезу. **Корпус и индексы в Git не пушим.**

Если готовой копии нет, соберите срезы командами ниже. Загрузка занимает около 9,2 ГБ, поддерживает продолжение и проверяет MD5. Для сборки оставьте 15–20 ГБ свободного места. Пилот формируется из полного среза, поэтому порядок команд важен.

```bash
tot download storage/raw
tot prepare storage/raw storage/full_500k_v1 --seed 42
tot pilot storage/full_500k_v1 storage/pilot --size 10000
tot validate storage/full_500k_v1
tot validate storage/pilot
```

Одинаковые исходники и `seed=42` дают всем один набор статей. `tot validate` проверяет уникальность ID, наличие ответов, количество записей, хеш и статистику длин. Обе проверки должны показать `coverage = 1.0`.

### Как связаны статьи и запросы

**Путь к срезу определяет, среди каких статей ищем. Поле `split` определяет, какие запросы оцениваем.** В таблице указано число запросов каждого сплита.

| Срез (`root`) | Статьи | `dev3` | `test` | Для чего |
|---|---:|---:|---:|---|
| `data/fixture` | 30 | 6 | — | Проверка кода |
| `storage/pilot` | 10 000 | 536 | — | Быстрые эксперименты |
| `storage/full_500k_v1` | 500 000 | 536 | 622 | Сравнение методов и финальная оценка |

Пилот — подмножество полного корпуса. На обоих срезах **одни и те же 536 запросов dev3 и все правильные ответы**. Меняется число фоновых статей. В фикстуре только 6 из этих запросов со своими ответами.

В каждом `<root>/corpus/` лежат три связанные таблицы и `manifest.json`. Отдельных папок для `dev3` и `test` нет.

| Файл | Что в нём |
|---|---|
| `queries.parquet` | Запросы с полями `query_id`, `split`, `text` |
| `qrels.parquet` | Связь `query_id → doc_id`. Ответ правильный, если `relevance > 0` |
| `docs.parquet` | Статья с этим `doc_id`, её заголовок, ссылка и текст |

`load_split(root)` по умолчанию выбирает `dev3` и возвращает запросы и их правильные ответы. Порядок финальной оценки описан в [E6](implementation.md#e6).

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

`gold[q.query_id]` — множество строковых ID правильных статей. Используйте его для проверки выдачи. В поиск передавайте только текст запроса.

<a id="bm25"></a>
## 4. Поиск и оценка BM25

Индекс собирается один раз для каждого нужного среза. Для 500 000 статей замените `storage/pilot` на `storage/full_500k_v1` во всех трёх командах, а `pilot-01` на `full-01`.

```bash
tot build storage/pilot
tot search storage/pilot "a movie about dreams within dreams" --max-df 0.03
tot evaluate storage/pilot storage/runs/pilot-01 --max-df 0.03
```

Для каждого прогона укажите новую папку в `storage/runs/`. Порог `0.03` совпадает с замерами E0. Параметры сборки индекса сохраняются в `database/bm25.json` рядом с `bm25.sqlite`.

<a id="roles"></a>
## 5. Подключить свой метод

Код пишем в `src/tot_search/`, эксперименты — в `notebooks/`. Задачи распределены в [PLAN.md](PLAN.md).

Реализуйте функцию поиска по [контракту](implementation.md#contract) и передайте её в [общий runner](src/tot_search/evaluation/runner.py) для оценки на dev3.

```python
from tot_search.evaluation.runner import run

stats = run("storage/pilot", retrieve, "storage/runs/my-method-01")
print(stats)
```

[Ноутбук с проверкой корпуса](notebooks/01_corpus.ipynb) · [Описание API](implementation.md#python-api) · [Протокол замеров](implementation.md#единый-протокол-замеров)
