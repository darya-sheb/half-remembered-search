import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import PCA

from tot_search.evaluation.benchmark import disk_mb, percentiles
from tot_search.evaluation.metrics import evaluate
from tot_search.retrieval.dense import DenseRetriever, load_vectors

ROOT = Path("storage/pilot")
STORAGE = ROOT / "vector_storage/lead"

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

def l2_norm(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x / np.maximum(norms, 1e-12), dtype=np.float32)

def measure_ram_192(idx_path, pca_path):
    code = f"""
import json, pickle, faiss, numpy as np
from tot_search.evaluation.benchmark import peak_mb
idx = faiss.read_index("{idx_path}")
with open("{pca_path}", "rb") as f:
    pca = pickle.load(f)
q = np.ones((1, 384), dtype=np.float32) / np.sqrt(384)
for _ in range(20):
    qp = pca.transform(q)
    qp = (qp / np.linalg.norm(qp)).astype(np.float32)
    idx.search(qp, 100)
print(json.dumps({{"peak_ram_query_mb": round(peak_mb(), 2)}}))
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return json.loads(out.strip())["peak_ram_query_mb"]

def main():
    dev, gold = load_dev3()
    doc_ids = pq.read_table(STORAGE / "rows.parquet")["doc_id"].to_pylist()
    vecs_384 = load_vectors(STORAGE / "vectors")

    base = DenseRetriever(ROOT, index_name="flat.faiss", candidate_k=100, n_threads=4)
    q_384 = base.encode_queries([q["text"] for q in dev], batch_size=64)

    base.search_vector(q_384[0], k=100)
    lat_384, runs_384 = [], {}
    for q, qv in zip(dev, q_384):
        t0 = perf_counter()
        ranked, _ = base.search_vector(qv, k=100)
        lat_384.append((perf_counter() - t0) * 1000.0)
        runs_384[q["query_id"]] = [d for d, _ in ranked]
    m_384 = evaluate(gold, runs_384)
    p_384 = percentiles(lat_384)

    t_fit = perf_counter()
    pca = PCA(n_components=192, random_state=42)
    vecs_192 = l2_norm(pca.fit_transform(vecs_384))
    fit_s = perf_counter() - t_fit
    var_ratio = float(np.sum(pca.explained_variance_ratio_))

    idx_192 = faiss.IndexFlatIP(192)
    idx_192.add(vecs_192)
    p192_path = STORAGE / "flat_pca192.faiss"
    faiss.write_index(idx_192, str(p192_path))

    import pickle
    pca_path = STORAGE / "pca192.pkl"
    with open(pca_path, "wb") as f:
        pickle.dump(pca, f)

    q0 = l2_norm(pca.transform(q_384[:1]))
    idx_192.search(q0, 100)

    lat_192, runs_192 = [], {}
    for q, qv in zip(dev, q_384):
        t0 = perf_counter()
        qp = l2_norm(pca.transform(qv.reshape(1, -1)))
        _, rids = idx_192.search(qp, 100)
        lat_192.append((perf_counter() - t0) * 1000.0)
        runs_192[q["query_id"]] = [doc_ids[int(r)] for r in rids[0] if r >= 0]
    m_192 = evaluate(gold, runs_192)
    p_192 = percentiles(lat_192)

    results = {
        "explained_variance_192d": round(var_ratio, 4),
        "pca_fit_time_s": round(fit_s, 3),
        "flat_384d": {
            "dim": 384,
            "MRR@10": round(m_384["MRR@10"], 4),
            "Success@10": round(m_384["Success@10"], 4),
            "Success@100": round(m_384["Success@100"], 4),
            "query_p50_ms": round(p_384["p50"], 3),
            "query_p95_ms": round(p_384["p95"], 3),
            "disk_mb": round(disk_mb(STORAGE / "flat.faiss"), 2),
        },
        "flat_pca_192d": {
            "dim": 192,
            "MRR@10": round(m_192["MRR@10"], 4),
            "Success@10": round(m_192["Success@10"], 4),
            "Success@100": round(m_192["Success@100"], 4),
            "query_p50_ms": round(p_192["p50"], 3),
            "query_p95_ms": round(p_192["p95"], 3),
            "disk_mb": round(disk_mb(p192_path), 2),
            "peak_ram_query_mb": measure_ram_192(p192_path, pca_path),
        },
    }
    Path("reports/e5b_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
