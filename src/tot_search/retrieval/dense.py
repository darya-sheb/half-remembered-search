import json
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import pyarrow.parquet as pq

from tot_search.contracts import Hit, Variant
from tot_search.data.sampling import id_hash
from tot_search.evaluation.benchmark import disk_mb, peak_mb
from tot_search.retrieval.encoding import encode_texts, load_model
from tot_search.text.chunking import MODEL_NAME

def load_vectors(vec_dir):
    parts = sorted(Path(vec_dir).glob("part_*.npy"))
    if not parts:
        raise FileNotFoundError(f"No vector shards in {vec_dir}")
    arrays = [np.load(p) for p in parts]
    return np.ascontiguousarray(np.vstack(arrays), dtype=np.float32)

def build_flat_index(storage_dir, id_sha256=None):
    start = perf_counter()
    storage_dir = Path(storage_dir)
    vecs = load_vectors(storage_dir / "vectors")
    table = pq.read_table(storage_dir / "rows.parquet")
    if len(vecs) != table.num_rows:
        raise ValueError("Vectors count differs from rows.parquet")
    if id_sha256 is not None:
        doc_ids = dict.fromkeys(table["doc_id"].to_pylist())
        if id_hash(doc_ids) != id_sha256:
            raise ValueError("Dense IDs differ from manifest")

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    path = storage_dir / "flat.faiss"
    faiss.write_index(index, str(path))

    stats = {
        "index_type": "FlatIP",
        "build_time_s": perf_counter() - start,
        "peak_ram_build_mb": peak_mb(),
        "disk_mb": disk_mb(path),
        "rows": int(vecs.shape[0]),
        "dim": int(vecs.shape[1]),
    }
    (storage_dir / "flat_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats

def build_hnsw_index(storage_dir, m=32, ef_construction=200):
    start = perf_counter()
    storage_dir = Path(storage_dir)
    vecs = load_vectors(storage_dir / "vectors")
    index = faiss.IndexHNSWFlat(vecs.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(vecs)
    path = storage_dir / "hnsw.faiss"
    faiss.write_index(index, str(path))

    stats = {
        "index_type": "HNSWFlat",
        "m": m,
        "ef_construction": ef_construction,
        "build_time_s": perf_counter() - start,
        "peak_ram_build_mb": peak_mb(),
        "disk_mb": disk_mb(path),
        "rows": int(vecs.shape[0]),
        "dim": int(vecs.shape[1]),
    }
    (storage_dir / "hnsw_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats

class DenseRetriever:
    def __init__(self, root, storage_name="lead", index_name="flat.faiss", model_name=MODEL_NAME,
                 ef_search=None, candidate_k=500, n_threads=None, device=None, source="dense"):
        root = Path(root)
        manifest = json.loads((root / "corpus/manifest.json").read_text())
        storage_dir = root / "vector_storage" / storage_name
        table = pq.read_table(storage_dir / "rows.parquet")
        self.doc_ids = table["doc_id"].to_pylist()
        if id_hash(dict.fromkeys(self.doc_ids)) != manifest["id_sha256"]:
            raise ValueError("Dense index and corpus differ")

        if n_threads is not None:
            faiss.omp_set_num_threads(n_threads)
        self.index = faiss.read_index(str(storage_dir / index_name))
        if ef_search is not None and hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = ef_search

        self.candidate_k = candidate_k
        self.source = source
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = load_model(self.model_name, self.device)
        return self._model

    def encode_queries(self, texts, batch_size=64):
        return encode_texts(self.model, list(texts), batch_size=batch_size)

    def search_vector(self, q_vec, k=100) -> tuple[list[tuple[str, float]], list[int]]:
        if k <= 0:
            return [], []
        top_n = min(max(k, self.candidate_k), self.index.ntotal)
        scores, row_ids = self.index.search(q_vec.reshape(1, -1), top_n)
        raw_ids = [int(r) for r in row_ids[0] if r >= 0]

        best = {}
        for r_id, score in zip(row_ids[0], scores[0]):
            if r_id < 0:
                continue
            doc_id = self.doc_ids[int(r_id)]
            val = float(score)
            if doc_id not in best or val > best[doc_id]:
                best[doc_id] = val

        ranked = sorted(best.items(), key=lambda x: (-x[1], x[0]))[:k]
        return ranked, raw_ids

    def retrieve(self, variant: Variant, k=100) -> list[Hit]:
        if not variant.text.strip() or k <= 0:
            return []
        q_vec = self.encode_queries([variant.text], batch_size=1)[0]
        ranked, _ = self.search_vector(q_vec, k=k)
        return [Hit(doc_id, rank, score, self.source, variant.variant_id)
                for rank, (doc_id, score) in enumerate(ranked, 1)]
