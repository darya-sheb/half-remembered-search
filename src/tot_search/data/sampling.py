import hashlib
import heapq
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from tot_search.contracts import Doc, Qrel, Query
from tot_search.data.corpus import iter_docs, iter_ids, read_docs, read_ids, read_rows, read_topics, write_rows
from tot_search.evaluation.benchmark import disk_mb, peak_mb, percentiles


def select_ids(ids, gold, size, seed):
    if size <= 0 or len(gold) > size:
        raise ValueError("Invalid sample size")

    def order(doc_id):
        return hashlib.sha256(f"{seed}:{doc_id}".encode()).digest(), doc_id

    candidates = (doc_id for doc_id in ids if doc_id not in gold)
    selected = set(heapq.nsmallest(size - len(gold), candidates, key=order))
    selected.update(gold)
    if len(selected) != size:
        raise ValueError("Not enough unique documents")
    return selected


def id_hash(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def validate(root):
    path = Path(root) / "corpus"
    manifest = json.loads((path / "manifest.json").read_text())
    ids = set()
    lengths = []
    for doc in iter_docs(root):
        if not isinstance(doc.doc_id, str) or not doc.doc_id or doc.doc_id in ids:
            raise ValueError(f"Invalid or duplicate doc_id: {doc.doc_id}")
        if not doc.title or not doc.url or not isinstance(doc.text, str):
            raise ValueError(f"Incomplete document: {doc.doc_id}")
        ids.add(doc.doc_id)
        lengths.append(len(doc.text))
    if len(ids) != manifest["docs"] or id_hash(ids) != manifest["id_sha256"]:
        raise ValueError("Document IDs differ from manifest")

    queries = list(read_rows(path / "queries.parquet", Query))
    qids = {q.query_id for q in queries}
    if not qids or len(qids) != len(queries):
        raise ValueError("Empty or duplicate query")
    for q in queries:
        if not isinstance(q.query_id, str) or not q.query_id or not q.split or not q.text.strip():
            raise ValueError(f"Invalid query: {q.query_id}")
    gold = set()
    pairs = set()
    labeled = set()
    for rel in read_rows(path / "qrels.parquet", Qrel):
        pair = rel.query_id, rel.doc_id
        if rel.query_id not in qids or pair in pairs or not isinstance(rel.doc_id, str):
            raise ValueError(f"Invalid qrel: {pair}")
        pairs.add(pair)
        if rel.relevance > 0:
            gold.add(rel.doc_id)
            labeled.add(rel.query_id)
    if qids != labeled or not gold <= ids:
        raise ValueError(f"Missing labels: {qids - labeled}, missing documents: {gold - ids}")
    stats = dict(queries=len(queries), splits=dict(Counter(q.split for q in queries)),
                 qrels=len(pairs), gold_docs=len(gold), coverage=len(ids & gold) / len(gold),
                 length_chars=dict(min=min(lengths), max=max(lengths), **percentiles(lengths)))
    for key, value in stats.items():
        if key in manifest and manifest[key] != value:
            raise ValueError(f"Manifest mismatch: {key}")
    return stats


def save(root, docs, queries, qrels, ids, seed, source, select_s):
    start = perf_counter()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "corpus"
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Use a new corpus version: {target}")
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / "corpus"
        path.mkdir()
        for name, rows, model in [("queries", queries, Query), ("qrels", qrels, Qrel), ("docs", docs, Doc)]:
            write_rows(path / f"{name}.parquet", rows, model)
        manifest = dict(version=root.name, source=source, seed=seed, docs=len(ids),
                        id_sha256=id_hash(ids), select_s=select_s, export_s=perf_counter() - start,
                        disk_mb=disk_mb(path), encoder="sentence-transformers/all-MiniLM-L6-v2")
        file = path / "manifest.json"
        file.write_text(json.dumps(manifest))
        manifest.update(validate(tmp), peak_ram_prepare_mb=peak_mb())
        file.write_text(json.dumps(manifest, indent=2) + "\n")
        path.replace(target)
    return manifest


def prepare(raw, root, size=500_000, seed=42):
    start = perf_counter()
    raw = Path(raw)
    queries, qrels = read_topics(raw)
    gold = {r.doc_id for r in qrels if r.relevance > 0}
    ids = select_ids(read_ids(raw / "trec-tot-2025-offsets.jsonl.gz"), gold, size, seed)
    docs = read_docs(raw / "trec-tot-2025-corpus.jsonl.gz", ids)
    return save(root, docs, queries, qrels, ids, seed, "TREC ToT 2025 / Zenodo 15356599",
                perf_counter() - start)


def pilot(full, root, size=10_000):
    start = perf_counter()
    path = Path(full) / "corpus"
    parent = json.loads((path / "manifest.json").read_text())
    queries = [q for q in read_rows(path / "queries.parquet", Query) if q.split == "dev3"]
    qids = {q.query_id for q in queries}
    qrels = [r for r in read_rows(path / "qrels.parquet", Qrel) if r.query_id in qids]
    gold = {r.doc_id for r in qrels if r.relevance > 0}
    ids = select_ids(iter_ids(full), gold, size, parent["seed"])
    docs = (d for d in iter_docs(full) if d.doc_id in ids)
    return save(root, docs, queries, qrels, ids, parent["seed"], parent["id_sha256"],
                perf_counter() - start)
