# Half Remembered Search

Ищет статьи английской Википедии по неточному описанию. Например, можно найти фильм по сцене с настольной игрой, из которой появляются животные.

BM25 ищет совпадения по словам, MiniLM — по смыслу во вводных абзацах статей (lead). Объединяем результаты с помощью RRF с весами 2:1 в пользу BM25. Поиск возвращает заголовки и ссылки на статьи.

## Результаты на 500 000 статей

На 622 запросах test-2025 гибрид дал на 48 попаданий в топ-100 больше, чем BM25. Прирост MRR@10 до округления составил 0,0547.

| Поиск | MRR@10 | Success@10 | Success@100 | p95, мс | Индексы, МБ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0,1854 | 29,42% | 45,50% | 716,89 | 2 684,05 |
| BM25 + MiniLM | **0,2400** | **35,21%** | **53,22%** | **737,15** | **3 212,47** |

Для поиска по векторам используем HNSW. На 536 запросах dev3 сжатие векторов с 384 до 192 измерений с помощью PCA почти не изменило MRR@10 при весах 2:1 (с 0,4140 до 0,4134). Выбрали 192D из-за меньшего индекса и более быстрого поиска. Скорость на dev3 сравнивали при равных весах.

В дополнительном прогоне на test версия 384D получила 0,2434 MRR@10. [Все замеры, сравнение способов разбиения статей и примеры ошибок](reports/dasha_experiments_report.md)

## Установка

Команды ниже рассчитаны на Linux или WSL, CPU, Python 3.11–3.12 и SQLite с FTS5. Для скачивания данных нужен `curl`. Выполняйте команды из корня репозитория.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]' -c requirements-reproduce.txt
```

### Быстрая проверка

В `data/fixture` есть 30 статей и только один набор запросов — dev3.

```bash
tot validate data/fixture
tot build data/fixture
tot search data/fixture "actress who played in a British television series" --max-df 0.03
tot evaluate data/fixture storage/runs/fixture-01 --max-df 0.03
```

## Воспроизведение на 500 000 статей

### 1. Подготовить корпус

```bash
full=storage/full_500k_v1
tot download storage/raw
tot prepare storage/raw "$full" --seed 42
tot validate "$full"
```

Исходные архивы занимают около 9 ГБ. Git игнорирует `storage/`, где хранятся корпус, индексы и результаты. Если корпус уже есть, задайте `full` и пропустите `download` и `prepare`.

В `corpus/manifest.json` проверьте покрытие разметки (`coverage = 1.0`) и SHA-256 списка ID (`cd96b5b2e895ed6fd8b566ddc965affc43856284f28dd225fd60b1cfc5c618af`).

### 2. Собрать индексы

**С нуля** запустите сборку с флагом `--encode-lead`. Программа скачает MiniLM с Hugging Face, сохранит модель в кеше и закодирует статьи. На CPU этот шаг занимает больше всего времени.

```bash
tot final build "$full" --encode-lead
```

**Если векторы уже есть**, положите в `$full/vector_storage/lead/` файл `rows.parquet` и один источник векторов 384D из той же сборки — `hnsw.faiss`, `flat.faiss` или `vectors/part_*.npy`. Запустите сборку без флага.

```bash
tot final build "$full"
```

В обоих случаях команда сохраняет BM25 в `$full/database/` и строит PCA и HNSW для 192D, если их ещё нет.

Из [ноутбука 09](notebooks/09_dev3_hnsw_pca_rrf_500k.ipynb) можно взять готовые `rows.parquet`, `lead_pca_384_to_192.npz` и `lead_pca192_hnsw.faiss` из одного прогона. Добавьте `--artifacts storage/runs/retrieval_500k` к `tot final build`, `tot final search` и `tot final evaluate`. С этими файлами проще сверить результаты с таблицей — при многопоточной пересборке HNSW позиции отдельных статей могут измениться.

### 3. Поиск и оценка

```bash
tot final search "$full" "a film about a boy who finds a board game that makes animals appear" -k 5
tot final evaluate "$full" storage/runs/submission-test/bm25 --system bm25
tot final evaluate "$full" storage/runs/submission-test/hybrid
```

По умолчанию `tot final evaluate` использует test. Для dev3 добавьте `--split dev3`. Каждый раз указывайте новую папку для результатов.

- `metrics.json` — метрики качества, p50, p95, размеры файлов и параметры запуска.
- `run.jsonl` — итоговая выдача по каждому запросу.
- `trace.jsonl` — время поиска. Для гибрида здесь же сохраняются списки кандидатов обеих систем и ранги RRF.

Каждый прогон идёт в отдельном процессе с одним запросом для прогрева. Время измеряем от получения запроса до выдачи, без загрузки индексов и модели. p95 зависит от процессора, SQLite и диска.

## Данные

| Срез | Статьи | Запросы | Назначение |
| --- | ---: | --- | --- |
| `full_500k_v1` | 500 000 | dev3 536, test 622 | Подбор системы и итоговый тест |
| `pilot` | 10 000 | dev3 536 | Быстрые эксперименты, включая E2 с чанкингом |
| Тестовый пилот | 10 000 | test 622 | Сравнение lead и fixed внутри итогового гибрида |

В полный корпус включили все 1 106 уникальных статей из разметки dev3 и test [TREC ToT 2025](https://trec-tot.github.io/guidelines). Остальные статьи отобрали по SHA-256 от `42:{doc_id}`. Разметку используем для отбора статей и оценки качества. Поиск получает только текст запроса.

В тестовом пилоте 608 уникальных ответов test и 9 392 фоновые статьи из полного корпуса. В обоих пилотах у правильного ответа меньше конкурентов, поэтому их метрики нельзя напрямую сравнивать с результатами на 500 000 статей.

## Материалы проекта

- [Техническое задание, архитектура и параметры](implementation.md)
- [Отчёты и метрики экспериментов](reports/), включая [состав корпуса](reports/e0.md)
- [Ноутбуки и команды для повторения анализа](notebooks/README.md)
- [CLI](src/tot_search/cli.py), [сборка индексов и поиск](src/tot_search/final.py), [оценка](src/tot_search/evaluation/runner.py)
