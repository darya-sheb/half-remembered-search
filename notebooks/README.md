# Аналитические ноутбуки

- [08_full_corpus_validation.ipynb](08_full_corpus_validation.ipynb) — **прямая проверка 500k против исходных 6.4M**: все официальные ID и размеры записей, независимые 24 576 текстов, скорректированные интервалы и практические критерии сходства.
- [06_max_df_analysis.ipynb](06_max_df_analysis.ipynb) — 14 порогов BM25 на пилоте, все 536 dev3; предыдущий эксперимент на 500k и 128 запросах; парные bootstrap-интервалы, графики качества и времени, сравнение корпусов на одинаковых запросах.
- [07_corpus_representativeness.ipynb](07_corpus_representativeness.ipynb) — целостность и покрытие, точное воспроизведение отбора пилота, смещение gold/background, распределения текстов, тематические прокси и перенос сложности поиска.

В ноутбуках сохранены выполненные выводы. Небольшие исходные результаты находятся в [analysis_data](analysis_data); их можно пушить вместе с ноутбуками. Корпус, SQLite, полный лог top-100 и повторно сгенерированные PNG/SVG остаются в игнорируемом `storage/`.

Для исполнения ячеек с сохранёнными результатами нужен Python из окружения проекта и зависимости `analysis`:

```bash
python -m pip install -e '.[dev,analysis]'
```

Откройте ноутбуки в Jupyter или VS Code и выполните Run All. По умолчанию `RECOMPUTE=False`: поиск, чтение больших корпусов и сеть не запускаются. Таблицы, интервалы из сохранённых рангов и графики доступны без локальных корпусов. Подробные bootstrap-интервалы сохранены в JSON; функция `paired_comparison` позволяет пересчитать их из рангов. Статические PNG/SVG создаются в `storage/analysis/figures/`.

Повторить поиск и аудит по локальным корпусам из корня проекта:

```bash
python notebooks/analysis_tools.py max-df --baseline storage/runs/pilot-bm25/run.jsonl
python notebooks/analysis_tools.py max-df --root storage/full_500k_v1 --sample-size 128 --dfs 0.01 0.03 0.05 0.1 --log storage/analysis/notebook_full/paired.jsonl --output notebooks/analysis_data/max_df_full_128.json --baseline storage/runs/full-bm25/run.jsonl
python notebooks/analysis_tools.py corpus
python notebooks/validate_full_corpus.py census
python notebooks/validate_full_corpus.py texts
```

Для нового объёма запросов, корпуса или реализации BM25 используйте новый `--log`: сигнатура препятствует смешиванию таких прогонов. Лог дописывается по отсутствующим парам `(query_id, max_df)`, поэтому прерванный прогон можно продолжить. Метрики проверяются одновременно по выдачам и сохранённым рангам; `0.03` сравнивается с существующим E0. Расширение сетки допускается в том же логе. Для удаления точек сетки используйте новый лог.

Проверка 500k по исходным 6.4M ID **выполнена**: MD5 официального offsets совпал; все 500 000 ID в точности совпали с заново восстановленным отбором. Для повторения поместите официальный `trec-tot-2025-offsets.jsonl.gz` в `storage/analysis/corpus_audit/raw/` или передайте `--offsets /path/to/file`.

`validate_full_corpus.py census` также сравнивает размеры всех сжатых записей и фиксирует независимую контрольную выборку: 4096 случайных блоков по 6 статей, seed 20261214. Фаза `texts` читает эти 24 576 текстов из официального корпуса пакетными HTTP Range-запросами; около 35 МБ вместо полного архива 9 ГБ. Для каждой статьи проверяются границы, gzip CRC и ID. Блоки сохраняются в `storage/analysis/corpus_full/blocks/` и повторно используются. Статистическая неопределённость учитывает зависимость соседних статей: bootstrap выполняется по блокам. Коррекция множественных сравнений и заранее заданные допуски раскрыты в ноутбуке 08.

Генератор структуры ноутбуков: `python notebooks/build_analysis_notebooks.py`. Он заменяет `.ipynb` исходными ячейками без выводов; затем `python notebooks/execute_analysis_notebooks.py` исполняет все три ноутбука через локальные Jupyter-ядра и сохраняет выводы. Для публикации в Git сохраняйте исполненные `.ipynb`, JSON из `analysis_data`, скрипты и этот README.
