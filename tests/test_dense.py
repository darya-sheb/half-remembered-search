import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tot_search.contracts import Doc, Variant
from tot_search.evaluation.runner import run
from tot_search.retrieval.dense import DenseRetriever, build_flat_index, build_hnsw_index
from tot_search.retrieval.encoding import build_lead_vectors
from tot_search.text.chunking import build_lead_chunks


def test_lead_truncation_limit():
    docs = [
        Doc("1", "Short", "u1", "Hello world"),
        Doc("2", "Long", "u2", "word " * 1000),
    ]
    chunks, stats = build_lead_chunks(docs, max_tokens=256)
    assert len(chunks) == 2
    assert all(c.n_tokens <= 256 for c in chunks)
    assert stats["truncated_docs"] == 1


def test_dense_end_to_end_and_chunk_dedup(tmp_path):
    src = tmp_path / "corpus"
    src.mkdir()
    for name in ("docs.parquet", "queries.parquet", "qrels.parquet", "manifest.json"):
        (src / name).write_bytes((__import__("pathlib").Path("data/fixture/corpus") / name).read_bytes())

    enc = build_lead_vectors(tmp_path, batch_size=16)
    vecs = np.load(tmp_path / "vector_storage/lead/vectors/part_0000.npy")
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    build_flat_index(tmp_path / "vector_storage/lead", id_sha256=enc["id_sha256"])
    build_hnsw_index(tmp_path / "vector_storage/lead", m=8, ef_construction=32)

    flat = DenseRetriever(tmp_path, index_name="flat.faiss")
    hnsw = DenseRetriever(tmp_path, index_name="hnsw.faiss", ef_search=32)

    q = Variant("q1", "raw", "British television series")
    hits_flat = flat.retrieve(q, k=5)
    hits_hnsw = hnsw.retrieve(q, k=5)

    assert len(hits_flat) == 5
    assert [h.rank for h in hits_flat] == [1, 2, 3, 4, 5]
    assert len({h.doc_id for h in hits_flat}) == 5
    assert len(hits_hnsw) == 5

    res = run(tmp_path, flat.retrieve, tmp_path / "run")
    assert 0.0 <= res["MRR@10"] <= 1.0



def test_multi_chunk_collapse(tmp_path):
    src = tmp_path / "corpus"
    src.mkdir()
    for name in ("docs.parquet", "queries.parquet", "qrels.parquet", "manifest.json"):
        (src / name).write_bytes((__import__("pathlib").Path("data/fixture/corpus") / name).read_bytes())

    build_lead_vectors(tmp_path, batch_size=16)
    storage = tmp_path / "vector_storage/lead"
    vecs = np.load(storage / "vectors/part_0000.npy")
    rows = pq.read_table(storage / "rows.parquet")

    dup_vecs = np.vstack([vecs, vecs[:5]])
    np.save(storage / "vectors/part_0000.npy", dup_vecs)
    dup_table = pa.Table.from_pydict({
        "row_id": list(range(len(dup_vecs))),
        "chunk_id": rows["chunk_id"].to_pylist() + [f"{d}:1" for d in rows["doc_id"].to_pylist()[:5]],
        "doc_id": rows["doc_id"].to_pylist() + rows["doc_id"].to_pylist()[:5],
    })
    pq.write_table(dup_table, storage / "rows.parquet")
    build_flat_index(storage)

    dense = DenseRetriever(tmp_path, candidate_k=50)
    hits = dense.retrieve(Variant("q1", "raw", "television"), k=10)
    doc_ids = [h.doc_id for h in hits]
    assert len(doc_ids) == len(set(doc_ids))