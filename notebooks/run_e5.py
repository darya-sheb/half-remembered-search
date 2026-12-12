import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq

from tot_search.evaluation.benchmark import disk_mb, percentiles
from tot_search.evaluation.metrics import ann_recall, evaluate
from tot_search.retrieval.dense import DenseRetriever

ROOT = Path("storage/full_500k_v1")
STORAGE = ROOT / "vector_storage/lead"
THREADS = 4


def load_dev3():
    queries = pq.read_table(ROOT / "corpus/queries.parquet").to_pylist()
    dev = [q for q in queries if q["split"] == "dev3"]
    qrels = pq.read_table(ROOT / "corpus/qrels.parquet").to_pylist()
    gold = {}
    for row in qrels:
        if row["relevance"] > 0:
            gold.setdefault(row["query_id"], set()).add(row["doc_id"])
    gold = {q["query_id"]: gold[q["query_id"]] for q in dev if q["query_id"] in gold}
    dev = [q for q in dev if q["query_id"] in gold]
    return dev, gold


def bench_index(index_name, ef_search, q_vecs, dev, gold):
    retriever = DenseRetriever(ROOT, index_name=index_name, ef_search=ef_search, candidate_k=100, n_threads=THREADS)
    retriever.search_vector(q_vecs[0], k=100)

    latencies = []
    runs = {}
    for q, q_vec in zip(dev, q_vecs):
        t0 = perf_counter()
        ranked, _ = retriever.search_vector(q_vec, k=100)
        latencies.append((perf_counter() - t0) * 1000.0)
        runs[q["query_id"]] = [doc_id for doc_id, _ in ranked]

    metrics = evaluate(gold, runs)
    pct = percentiles(latencies)
    return runs, {
        "index": index_name,
        "efSearch": ef_search,
        "MRR@10": round(metrics["MRR@10"], 4),
        "Success@10": round(metrics["Success@10"], 4),
        "Success@100": round(metrics["Success@100"], 4),
        "query_p50_ms": round(pct["p50"], 3),
        "query_p95_ms": round(pct["p95"], 3),
        "disk_mb": round(disk_mb(STORAGE / index_name), 2),
    }


def measure_isolated_ram(index_name, ef_search):
    code = f"""
import json, numpy as np
from tot_search.evaluation.benchmark import peak_mb
from tot_search.retrieval.dense import DenseRetriever
r = DenseRetriever("{ROOT}", index_name="{index_name}", ef_search={ef_search!r}, candidate_k=100, n_threads={THREADS})
q = np.ones((384,), dtype=np.float32) / np.sqrt(384)
for _ in range(20):
    r.search_vector(q, k=100)
print(json.dumps({{"peak_ram_query_mb": round(peak_mb(), 2)}}))
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return json.loads(out.strip())["peak_ram_query_mb"]


def main():
    dev, gold = load_dev3()
    base = DenseRetriever(ROOT, index_name="flat.faiss", candidate_k=100, n_threads=THREADS)
    q_vecs = base.encode_queries([q["text"] for q in dev], batch_size=64)

    flat_runs, flat_row = bench_index("flat.faiss", None, q_vecs, dev, gold)
    flat_row["ANN_Recall@100"] = 1.0
    flat_row["peak_ram_query_mb"] = measure_isolated_ram("flat.faiss", None)
    flat_row["build_time_s"] = round(json.loads((STORAGE / "flat_stats.json").read_text())["build_time_s"], 2)
    flat_row["peak_ram_build_mb"] = round(json.loads((STORAGE / "flat_stats.json").read_text())["peak_ram_build_mb"], 2)

    hnsw_meta = json.loads((STORAGE / "hnsw_stats.json").read_text())
    results = [flat_row]

    for ef in (64, 128, 256, 512):
        hnsw_runs, row = bench_index("hnsw.faiss", ef, q_vecs, dev, gold)
        row["ANN_Recall@100"] = round(ann_recall(flat_runs, hnsw_runs, k=100), 4)
        row["peak_ram_query_mb"] = measure_isolated_ram("hnsw.faiss", ef)
        row["build_time_s"] = round(hnsw_meta["build_time_s"], 2)
        row["peak_ram_build_mb"] = round(hnsw_meta["peak_ram_build_mb"], 2)
        results.append(row)

    out_path = Path("reports/e5_results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
