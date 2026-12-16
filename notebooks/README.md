# Ноутбуки и эксперименты

| Ноутбук | Содержание |
| --- | --- |
| [01](01_corpus.ipynb) | Подготовка корпуса и проверка данных |
| [04](04_hybrid.ipynb) | BM25, MiniLM, RRF и варианты запросов |
| [05](05_chunks_topics.ipynb) | Разбиение статей на фрагменты и переранжирование по темам |
| [06](06_max_df_analysis.ipynb) | Как `max_df` влияет на качество и скорость BM25 на двух корпусах |
| [07](07_corpus_representativeness.ipynb) | Проверка отбора пилота, сравнение размеченных и фоновых статей, сложность поиска |
| [08](08_full_corpus_validation.ipynb) | Сравнение 500 тыс. статей с исходными 6,4 млн по ID, размерам записей и выборке текстов |
| [09](09_dev3_hnsw_pca_rrf_500k.ipynb) | Выбор размерности векторов для HNSW и веса BM25 на 500k, dev3 |
| [10](10_test_bm25_vs_hybrid_500k.ipynb) | BM25 и гибрид на 500k, test |
| [11](11_build_test_pilot_fixed_10k.ipynb) | Сборка тестового пилота и индекса фрагментов фиксированной длины (fixed) |
| [12](12_test_lead_vs_fixed_10k.ipynb) | Сравнение вводных абзацев (lead) и fixed на тестовом пилоте |

Результаты видны на GitHub. Для повторения итогового теста на 500 тыс. статей см. [команды запуска](../README.md#воспроизведение-на-500-000-статей) и [отчёт](../reports/dasha_experiments_report.md).

## Как запустить ноутбуки 06–08

В окружении проекта установите зависимости для анализа.

```bash
python -m pip install -e '.[dev,analysis]'
```

В Jupyter или VS Code выберите **Run All**. По умолчанию `RECOMPUTE=False`, поэтому для таблиц и графиков хватит [сохранённых результатов](analysis_data/). Корпус и сеть не нужны. Графики в PNG и SVG появятся в `storage/analysis/figures/`.

В JSON уже есть доверительные интервалы. Функция `paired_comparison` пересчитывает их по сохранённым рангам методом бутстрэпа.

## Как повторить расчёты

Запускайте команды из корня проекта. Корпуса, базы SQLite и полные логи выдачи хранятся в `storage/`.

```bash
python notebooks/analysis_tools.py max-df --baseline storage/runs/pilot-bm25/run.jsonl
python notebooks/analysis_tools.py max-df --root storage/full_500k_v1 --sample-size 128 --dfs 0.01 0.03 0.05 0.1 --log storage/analysis/notebook_full/paired.jsonl --output notebooks/analysis_data/max_df_full_128.json --baseline storage/runs/full-bm25/run.jsonl
python notebooks/analysis_tools.py corpus
python notebooks/validate_full_corpus.py census
python notebooks/validate_full_corpus.py texts
```

### Порог BM25

На пилоте проверили 14 значений `max_df` на всех 536 запросах dev3. На 500 тыс. статей — четыре значения на 128 запросах. Ноутбук 06 сравнивает оба корпуса на одних и тех же запросах. Метрики сверяем по выдаче и сохранённым рангам, результат при `0.03` — с E0.

После перерыва повторите команду с тем же `--log`. Скрипт добавит только недостающие пары `(query_id, max_df)`. Так же можно добавить пороги. Если убираете пороги, меняете корпус, число запросов или реализацию BM25, укажите новый лог.

### Проверка корпуса

Для `census` положите официальный `trec-tot-2025-offsets.jsonl.gz` в `storage/analysis/corpus_audit/raw/` или укажите `--offsets /path/to/file`. В нашем прогоне MD5 файла совпал с официальным, а повторный отбор дал те же 500 000 ID.

1. `census` сравнивает размеры всех сжатых записей и случайно выбирает 4 096 блоков по 6 статей с `seed=20261214`.
2. `texts` загружает эти 24 576 текстов через HTTP Range (около 35 МБ из 9 ГБ). Для каждой статьи скрипт проверяет границы записи, CRC gzip и ID. При повторном запуске он берёт блоки из `storage/analysis/corpus_full/blocks/`.

Соседние статьи могут быть связаны, поэтому для бутстрэпа берём целые блоки. В ноутбуке 08 указаны поправки на множественные сравнения и допустимые различия между корпусами.
