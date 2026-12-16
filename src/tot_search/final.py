import json
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from tot_search.contracts import Variant
from tot_search.evaluation.runner import run
from tot_search.pipeline import Pipeline
from tot_search.retrieval.bm25 import BM25, build as build_bm25

MAX_DF = 0.03
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
THREADS = 4
DIMENSIONS = 192
WEIGHTS = (2, 1)


def build(root, artifacts, encode_lead=False):
    import faiss
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits

    from tot_search.data.sampling import id_hash
    from tot_search.retrieval.dense import load_vectors
    from tot_search.retrieval.encoding import build_lead_vectors

    lead = root / "vector_storage/lead"
    rows_path = lead / "rows.parquet"
    index_path = artifacts / "lead_pca192_hnsw.faiss"
    projection_path = artifacts / "lead_pca_384_to_192.npz"
    if encode_lead and not rows_path.is_file():
        torch.set_num_threads(THREADS)
        print("Кодируем lead-векторы MiniLM на CPU", file=sys.stderr, flush=True)
        build_lead_vectors(root, device="cpu", revision=REVISION, progress=True)
    if not rows_path.is_file():
        raise FileNotFoundError(f"{rows_path}: provide lead artifacts or pass --encode-lead")

    # Validate row order before pairing the reconstructed vectors with the stored IDs.
    manifest = json.loads((root / "corpus/manifest.json").read_text())
    with pq.ParquetFile(rows_path) as file:
        rows = file.read(columns=["row_id", "doc_id"])
    if (rows.num_rows != manifest["docs"] or id_hash(rows["doc_id"].to_pylist()) != manifest["id_sha256"]
            or not np.array_equal(rows["row_id"].to_numpy(), np.arange(rows.num_rows))):
        raise ValueError("Lead rows differ from the corpus or vector order")

    reused = index_path.is_file() and projection_path.is_file()
    if not reused:
        sources = (lead / "hnsw.faiss", lead / "flat.faiss")
        source = next((path for path in sources if path.is_file()), None)
        if source is None:
            vectors = load_vectors(lead / "vectors")
        else:
            original = faiss.read_index(str(source))
            vectors = original.reconstruct_n()
            del original
        if vectors.shape != (rows.num_rows, 384):
            raise ValueError("Expected one 384D lead vector per article")

        print("Обучаем PCA на lead-векторах корпуса", file=sys.stderr, flush=True)
        with threadpool_limits(THREADS):
            pca = PCA(n_components=DIMENSIONS, random_state=42).fit(vectors)
            compressed = np.ascontiguousarray(pca.transform(vectors), dtype=np.float32)
        del vectors
        faiss.normalize_L2(compressed)
        faiss.omp_set_num_threads(THREADS)
        index = faiss.IndexHNSWFlat(DIMENSIONS, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        for start in range(0, len(compressed), 50_000):
            index.add(compressed[start:start + 50_000])
            print(f"HNSW: {index.ntotal}/{len(compressed)}", file=sys.stderr, flush=True)
        artifacts.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=artifacts) as temporary:
            stage = Path(temporary)
            faiss.write_index(index, str(stage / index_path.name))
            np.savez(stage / projection_path.name, mean=pca.mean_, components=pca.components_)
            (stage / projection_path.name).replace(projection_path)
            (stage / index_path.name).replace(index_path)
    else:
        dense_retriever(root, artifacts)

    db = root / "database/bm25.sqlite"
    if not db.is_file() or not db.with_suffix(".json").is_file():
        print("Собираем SQLite FTS5", file=sys.stderr, flush=True)
        build_bm25(root)
    with closing(BM25(root, MAX_DF)):
        pass
    return dict(docs=rows.num_rows, id_sha256=manifest["id_sha256"], reused_pca=reused,
                index=str(index_path), projection=str(projection_path), bm25=str(db))


def dense_retriever(root, artifacts):
    import faiss
    import numpy as np
    import torch

    from tot_search.retrieval.dense import DenseRetriever
    from tot_search.retrieval.encoding import load_model

    class ProjectedLead(DenseRetriever):
        @property
        def model(self):
            if self._model is None:
                self._model = load_model(MODEL, "cpu", REVISION)
            return self._model

        def encode_queries(self, texts, batch_size=64):
            vectors = super().encode_queries(texts, batch_size)
            projected = np.ascontiguousarray((vectors - mean) @ components.T, dtype=np.float32)
            faiss.normalize_L2(projected)
            return projected

    with np.load(artifacts / "lead_pca_384_to_192.npz") as pca:
        mean, components = pca["mean"], pca["components"]
    torch.set_num_threads(THREADS)
    dense = ProjectedLead(root, index_name=(artifacts / "lead_pca192_hnsw.faiss").resolve(),
                          ef_search=256, candidate_k=500, n_threads=THREADS, device="cpu")
    if (mean.shape != (384,) or components.shape != (DIMENSIONS, 384)
            or dense.index.d != DIMENSIONS or dense.index.ntotal != len(dense.doc_ids)
            or not isinstance(dense.index, faiss.IndexHNSWFlat)
            or dense.index.metric_type != faiss.METRIC_INNER_PRODUCT):
        raise ValueError("Expected matching PCA 384 -> 192 and HNSW lead artifacts")
    return dense


def search(root, artifacts, query, k):
    with closing(BM25(root, MAX_DF)) as bm25:
        dense = dense_retriever(root, artifacts)
        pipeline = Pipeline(bm25.retrieve, dense.retrieve, query_mode="raw_deep", branch_weights=WEIGHTS)
        hits = pipeline.retrieve(Variant("raw", "raw", query), k)
        return [dict(rank=h.rank, doc_id=h.doc_id, score=h.score, title=title, url=url)
                for h in hits for title, url in [bm25.page(h.doc_id)]]


def evaluate(root, artifacts, output, split, system):
    db = root / "database/bm25.sqlite"
    files = [db]
    config = dict(system=system, max_df=MAX_DF, device="cpu", query_mode="raw", depth=100,
                  cache=False, threads=1)
    with closing(BM25(root, MAX_DF)) as bm25:
        retrieve = bm25.retrieve
        if system == "hybrid":
            dense = dense_retriever(root, artifacts)
            retrieve = Pipeline(retrieve, dense.retrieve, query_mode="raw_deep", branch_weights=WEIGHTS).retrieve
            config.update(query_mode="raw_deep", threads=THREADS, model=MODEL, model_revision=REVISION,
                          representation="lead", pca_dimensions=DIMENSIONS, hnsw_m=32,
                          hnsw_ef_construction=200, hnsw_ef_search=256, candidate_k=500,
                          rrf_constant=60, rrf_weights=dict(zip(("bm25", "dense"), WEIGHTS)))
            files += [root / "vector_storage/lead/rows.parquet", artifacts / "lead_pca192_hnsw.faiss",
                      artifacts / "lead_pca_384_to_192.npz"]
        config["index_mb"] = sum(path.stat().st_size for path in files) / 1e6
        return run(root, retrieve, output, split, config, progress=True)
