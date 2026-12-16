import json
import pickle
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import PCA

from tot_search.evaluation.benchmark import disk_mb, peak_mb, percentiles
from tot_search.evaluation.metrics import ann_recall, evaluate
from tot_search.retrieval.dense import DenseRetriever, load_vectors

THREADS = 4

def load_dev3(root):
    queries = pq.read_table(root / "corpus/queries.parquet").to_pylist()
    dev = [q for q in queries if q["split"] == "dev3"]
    qrels = pq.read_table(root / "corpus/qrels.parquet").to_pylist()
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

def measure_ram(idx_path, param_attr, param_val):
    code = f"""
import json, faiss, numpy as np
from tot_search.evaluation.benchmark import peak_mb
faiss.omp_set_num_threads({THREADS})
idx = faiss.read_index("{idx_path}")
if "{param_attr}" == "efSearch":
    idx.hnsw.efSearch = {param_val}
elif "{param_attr}" == "nprobe":
    idx.nprobe = {param_val}
q = np.ones((1, 384), dtype=np.float32) / np.sqrt(384)
for _ in range(20):
    idx.search(q, 100)
print(json.dumps({{"peak_ram_query_mb": round(peak_mb(), 2)}}))
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return json.loads(out.strip())["peak_ram_query_mb"]

def measure_ram_pca(idx_path, pca_path):
    code = f"""
import json, pickle, faiss, numpy as np
from tot_search.evaluation.benchmark import peak_mb
faiss.omp_set_num_threads({THREADS})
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

def eval_faiss(idx, doc_ids, q_vecs, dev, gold, label, params, idx_path, build_s, build_ram, p_attr, p_val):
    faiss.omp_set_num_threads(THREADS)
    if p_attr == "efSearch":
        idx.hnsw.efSearch = p_val
    elif p_attr == "nprobe":
        idx.nprobe = p_val

    idx.search(q_vecs[:1], 100)
    latencies = []
    runs = {}
    for q, qv in zip(dev, q_vecs):
        t0 = perf_counter()
        _, rids = idx.search(qv.reshape(1, -1), 100)
        latencies.append((perf_counter() - t0) * 1000.0)
        runs[q["query_id"]] = [doc_ids[int(r)] for r in rids[0] if r >= 0]

    m = evaluate(gold, runs)
    pct = percentiles(latencies)
    return runs, {
        "index": label,
        "params": params,
        "MRR@10": round(m["MRR@10"], 4),
        "Success@10": round(m["Success@10"], 4),
        "Success@100": round(m["Success@100"], 4),
        "query_p50_ms": round(pct["p50"], 3),
        "query_p95_ms": round(pct["p95"], 3),
        "build_time_s": round(build_s, 2),
        "peak_ram_build_mb": round(build_ram, 2),
        "peak_ram_query_mb": measure_ram(idx_path, p_attr, p_val),
        "disk_mb": round(disk_mb(idx_path), 2),
    }

def run_split(name, root_path, nlist, nprobes, efs, run_pca=False):
    root = Path(root_path)
    storage = root / "vector_storage/lead"
    dev, gold = load_dev3(root)
    doc_ids = pq.read_table(storage / "rows.parquet")["doc_id"].to_pylist()
    vecs = load_vectors(storage / "vectors")
    dim = vecs.shape[1]

    base = DenseRetriever(root, index_name="flat.faiss", candidate_k=100, n_threads=THREADS)
    q_vecs = base.encode_queries([q["text"] for q in dev], batch_size=64)

    rows = []
    flat_path = storage / "flat.faiss"
    flat_idx = faiss.read_index(str(flat_path))
    flat_meta = json.loads((storage / "flat_stats.json").read_text())
    flat_runs, r_flat = eval_faiss(
        flat_idx, doc_ids, q_vecs, dev, gold, "FlatIP", "exact",
        flat_path, flat_meta["build_time_s"], flat_meta["peak_ram_build_mb"], "", 0
    )
    r_flat["ANN_Recall@100"] = 1.0
    rows.append(r_flat)

    hnsw_path = storage / "hnsw.faiss"
    if not hnsw_path.exists():
        t0 = perf_counter()
        h_idx = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
        h_idx.hnsw.efConstruction = 200
        h_idx.add(vecs)
        faiss.write_index(h_idx, str(hnsw_path))
        h_build_s, h_build_ram = perf_counter() - t0, peak_mb()
    else:
        h_idx = faiss.read_index(str(hnsw_path))
        h_meta = json.loads((storage / "hnsw_stats.json").read_text())
        h_build_s, h_build_ram = h_meta["build_time_s"], h_meta["peak_ram_build_mb"]

    for ef in efs:
        h_runs, r_h = eval_faiss(
            h_idx, doc_ids, q_vecs, dev, gold, "HNSWFlat", f"M=32, efSearch={ef}",
            hnsw_path, h_build_s, h_build_ram, "efSearch", ef
        )
        r_h["ANN_Recall@100"] = round(ann_recall(flat_runs, h_runs, k=100), 4)
        rows.append(r_h)

    t0 = perf_counter()
    quantizer = faiss.IndexFlatIP(dim)
    ivf_idx = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf_idx.train(vecs)
    ivf_idx.add(vecs)
    ivf_path = storage / "ivf_flat.faiss"
    faiss.write_index(ivf_idx, str(ivf_path))
    ivf_build_s, ivf_build_ram = perf_counter() - t0, peak_mb()

    for np_val in nprobes:
        ivf_runs, r_ivf = eval_faiss(
            ivf_idx, doc_ids, q_vecs, dev, gold, "IVFFlat", f"nlist={nlist}, nprobe={np_val}",
            ivf_path, ivf_build_s, ivf_build_ram, "nprobe", np_val
        )
        r_ivf["ANN_Recall@100"] = round(ann_recall(flat_runs, ivf_runs, k=100), 4)
        rows.append(r_ivf)

    t0 = perf_counter()
    pq_quantizer = faiss.IndexFlatIP(dim)
    pq_idx = faiss.IndexIVFPQ(pq_quantizer, dim, nlist, 48, 8, faiss.METRIC_INNER_PRODUCT)
    pq_idx.train(vecs)
    pq_idx.add(vecs)
    pq_path = storage / "ivf_pq.faiss"
    faiss.write_index(pq_idx, str(pq_path))
    pq_build_s, pq_build_ram = perf_counter() - t0, peak_mb()

    for np_val in nprobes:
        pq_runs, r_pq = eval_faiss(
            pq_idx, doc_ids, q_vecs, dev, gold, "IVFPQ", f"nlist={nlist}, m=48, nprobe={np_val}",
            pq_path, pq_build_s, pq_build_ram, "nprobe", np_val
        )
        r_pq["ANN_Recall@100"] = round(ann_recall(flat_runs, pq_runs, k=100), 4)
        rows.append(r_pq)

    pca_res = None
    if run_pca:
        t_fit = perf_counter()
        pca = PCA(n_components=192, random_state=42)
        vecs_192 = l2_norm(pca.fit_transform(vecs))
        fit_s = perf_counter() - t_fit
        var_ratio = float(np.sum(pca.explained_variance_ratio_))

        t_idx = perf_counter()
        faiss.omp_set_num_threads(THREADS)
        idx_192 = faiss.IndexFlatIP(192)
        idx_192.add(vecs_192)
        p192_path = storage / "flat_pca192.faiss"
        faiss.write_index(idx_192, str(p192_path))
        build_192_s = perf_counter() - t_idx

        pca_path = storage / "pca192.pkl"
        with open(pca_path, "wb") as f:
            pickle.dump(pca, f)

        idx_192.search(l2_norm(pca.transform(q_vecs[:1])), 100)
        lat_192, runs_192 = [], {}
        for q, qv in zip(dev, q_vecs):
            t0 = perf_counter()
            qp = l2_norm(pca.transform(qv.reshape(1, -1)))
            _, rids = idx_192.search(qp, 100)
            lat_192.append((perf_counter() - t0) * 1000.0)
            runs_192[q["query_id"]] = [doc_ids[int(r)] for r in rids[0] if r >= 0]

        m_192 = evaluate(gold, runs_192)
        p_192 = percentiles(lat_192)
        pca_res = {
            "explained_variance_192d": round(var_ratio, 4),
            "pca_fit_time_s": round(fit_s, 2),
            "build_time_s": round(build_192_s, 2),
            "MRR@10": round(m_192["MRR@10"], 4),
            "Success@10": round(m_192["Success@10"], 4),
            "Success@100": round(m_192["Success@100"], 4),
            "ANN_Recall@100": round(ann_recall(flat_runs, runs_192, k=100), 4),
            "query_p50_ms": round(p_192["p50"], 3),
            "query_p95_ms": round(p_192["p95"], 3),
            "peak_ram_query_mb": measure_ram_pca(p192_path, pca_path),
            "disk_mb": round(disk_mb(p192_path), 2),
        }

    print(f"=== {name} ===")
    for r in rows:
        print(r)
    if pca_res:
        print(f"=== {name} PCA 192D ===")
        print(pca_res)
    return {"ann": rows, "pca_192d": pca_res}

def main():
    out = {
        "pilot_10k_dev3": run_split("pilot_10k_dev3", "storage/pilot", nlist=100, nprobes=(10, 25), efs=(64, 256), run_pca=False),
        "full_500k_dev3": run_split("full_500k_dev3", "storage/full_500k_v1", nlist=512, nprobes=(32, 64), efs=(128, 256), run_pca=True),
    }
    Path("reports/e5_ann_results.json").write_text(json.dumps(out, indent=2) + "\n")

if __name__ == "__main__":
    main()
