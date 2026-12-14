# Лиза · E2 и E4

Основа: ветка `ira-hybrid`, коммит `51d7960`, включая код Андрея из main.

`text/chunking.py`: fixed и recursive, одинаковый лимит текста и overlap, заголовок в каждом чанке.
`ranking/topics.py`: TF-IDF + NMF, сохранение модели, тематическая перестановка того же пула.
`notebooks/05_chunks_topics.ipynb`: E2 на пилоте и E4 на пилоте и 500k.

E2, пилот: MRR@10 lead 0.3969, recursive 0.4369, fixed 0.4368. Дополнительный текст помогает; преимущество recursive перед fixed не подтверждено. На полном срезе чанки не проверялись.
E4: темы ухудшают MRR@10 на обоих пулах Иры. Выбран вес 0; конфиг в `configs/liza_topics.json`. Оба сравнения используют 536 запросов dev3.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python notebooks/run_e2.py --root storage/pilot --output storage/runs/liza/pilot/e2 --device mps
python notebooks/run_e4.py --root storage/pilot --pool storage/ira/pilot/pool.json --output storage/runs/liza/pilot/e4
python notebooks/run_e4.py --root storage/full_500k_v1 --pool storage/ira/full_500k_v1/pool.json --output storage/runs/liza/full_500k_v1/e4 --model storage/runs/liza/pilot/e4/topics.joblib
python notebooks/report_liza.py --e2 storage/runs/liza/pilot/e2 --e4-pilot storage/runs/liza/pilot/e4 --e4-full storage/runs/liza/full_500k_v1/e4
```

На CPU/CUDA замените `--device mps` на `cpu`/`cuda`. Для повторного замера выберите новую папку `--output`. Совпадающие готовые входы и векторы E2 переиспользуются; изменение параметров требует новой папки артефактов.

Модель тем: `storage/runs/liza/pilot/e4/topics.joblib`. В каждой папке E4 лежат тематические векторы с соответствующими списками ID, исходный пул, выдачи для трёх весов и `summary.json` с выбранным весом. Результаты: `reports/e2.md`, `reports/e4.md`.

Для нового запроса и новых кандидатов:

```python
from tot_search.ranking.topics import TopicModel

model = TopicModel.load("storage/runs/liza/pilot/e4/topics.joblib")
query_vector = model.transform([query])[0]
candidate_vectors = model.transform_docs(candidate_docs)
hits = model.rerank(query, rrf_hits, candidate_docs, weight=weight)
```

`candidate_docs` — статьи `Doc` из соответствующего корпуса, `rrf_hits` — исходный top-100. При весе 0 или нулевом векторе запроса сохраняется порядок RRF. Test не запускался.
