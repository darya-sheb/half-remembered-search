# Что сделал Андрей (`dense-retrieval`)

Реализован плотный векторный поиск (Dense Retrieval) на базе `sentence-transformers/all-MiniLM-L6-v2` и библиотеки `FAISS`, добавлены юнит-тесты и проведён эксперимент E5 (`FlatIP` vs `HNSW`) на 500 000 статей.

## 1. Добавленные и обновлённые файлы

- `pyproject.toml` — добавлены зависимости `torch`, `transformers`, `sentence-transformers`, `faiss-cpu`, `numpy`.
- `src/tot_search/contracts.py` — добавлен датакласс `Chunk(chunk_id, doc_id, text, n_tokens)`.
- `src/tot_search/text/chunking.py` — подготовка `lead`-фрагментов (заголовок + начало текста статьи, строго до 256 токенов с учётом спецтокенов) и подсчёт доли усечённых документов.
- `src/tot_search/retrieval/encoding.py` — батчевое кодирование через `all-MiniLM-L6-v2` (автовыбор `cuda` / `mps` / `cpu`), L2-нормирование векторов (384D, `float32`), сохранение шардами (`vectors/part_*.npy`) и формирование `rows.parquet` (`row_id, chunk_id, doc_id`).
- `src/tot_search/retrieval/dense.py` — сборка индексов `FlatIP` и `HNSWFlat` (Inner Product), проверка `id_sha256` по манифесту корпуса, класс `DenseRetriever` с методом `retrieve(variant, k) -> list[Hit]` и свёрткой нескольких чанков одной статьи по максимальному скору (для эксперимента E2).
- `tests/test_dense.py` — 3 юнит-теста: проверка лимита в 256 токенов, сквозной поиск (`FlatIP` + `HNSW`) с проверкой L2-нормы и дедупликация нескольких чанков одного `doc_id`.
- `notebooks/run_e5.py` — воспроизводимый бенчмарк для E5 по протоколу замеров (предварительное кодирование запросов, прогрев, `omp_set_num_threads(4)`, изолированный замер пиковой RAM в отдельных процессах).
- `reports/e5.md` и `reports/e5_results.json` — сводная таблица и выводы по эксперименту E5 на 500k.

## 2. Как использовать в коде

1. Установить обновлённые зависимости:
   ```bash
   python -m pip install -e '.[dev]'
   ```
2. Положить скачанные с общего диска артефакты (`flat.faiss`, `hnsw.faiss`, `rows.parquet`) в папку `storage/<срез>/vector_storage/lead/` (а шарды `part_*.npy` — в `vector_storage/lead/vectors/`).
3. Пример вызова поиска:
   ```python
   from tot_search.contracts import Variant
   from tot_search.retrieval.dense import DenseRetriever

   dense = DenseRetriever("storage/full_500k_v1", index_name="flat.faiss")
   hits = dense.retrieve(Variant("q1", "raw", "your query"), k=100)
   ```
   Для использования HNSW-индекса достаточно передать `index_name="hnsw.faiss", ef_search=256`.

4. Кодирование пользовательских чанков (для эксперимента E2):
   ```python
   from tot_search.retrieval.encoding import encode_chunks

   encode_chunks(chunks, out_dir="storage/pilot/vector_storage/chunks_e2", batch_size=128)
   ```


## 3. Ключевые результаты (500k, `dev3`, 536 запросов)

- **Статистика кодирования (`full_500k_v1`):** усечено **55.09%** статей (`275 426 / 500 000`), скорость на Apple M2 (`mps:0`) — `236.5 док/с`, размер матрицы векторов — `768 МБ`.
- **Точный поиск (`FlatIP`):** `MRR@10 = 0.1368`, `Success@10 = 0.2425`, `Success@100 = 0.4907`, задержка поиска по индексу `p95 = 15.34 ms` (полный `retrieve` с энкодером запроса — `30.46 ms`).
- **Приближённый поиск (`HNSWFlat`, `M=32`, `efConstruction=200`, рекомендуемый `efSearch=256`):** `ANN Recall@100 = 0.9793`, `MRR@10 = 0.1377`, `Success@100 = 0.4963`, задержка поиска по индексу `p95 = 1.23 ms` (ускорение в **12.4×** при размере индекса `904.07 МБ`).
- **Сжатие размерности (`E5b`, PCA `384D -> 192D` + L2-норма на пилоте):** сохраняет **92.35%** дисперсии, уменьшает индекс и память ровно в **2×** (`15.36 -> 7.68 МБ`), ускоряет поиск `p95` в **1.7×** (`0.382 -> 0.220 ms`) при сохранении полноты (`Success@100`: `0.8937 -> 0.8918`, `MRR@10`: `0.3969 -> 0.3833`). Подробности — в `reports/e5.md` и `notebooks/run_e5b.py`.
