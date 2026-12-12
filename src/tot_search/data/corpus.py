import gzip
import json
import re
from dataclasses import astuple, fields
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tot_search.contracts import Doc, Qrel, Query


def read_topics(raw, splits=("dev3", "test")):
    queries, qrels = [], []
    for split in splits:
        prefix = Path(raw) / f"{split}-2025"
        with open(f"{prefix}-queries.jsonl", encoding="utf8") as file:
            for line in file:
                row = json.loads(line)
                queries.append(Query(str(row["query_id"]), split, row["query"]))
        with open(f"{prefix}-qrel.txt", encoding="utf8") as file:
            for line in file:
                qid, _, doc_id, rel = line.split()
                qrels.append(Qrel(qid, doc_id, int(rel)))
    return queries, qrels


def read_ids(path):
    with gzip.open(path) as file:
        for line in file:
            yield str(json.loads(line)["id"])


def read_docs(path, ids):
    prefix = re.compile(rb'\{"id": "(\d+)"')
    with gzip.open(path) as file:
        for line in file:
            match = prefix.match(line)
            if match and match[1].decode() not in ids:
                continue
            row = json.loads(line)
            doc_id = str(row["id"])
            if doc_id in ids:
                yield Doc(doc_id, row["title"], row["url"], row["text"])


def write_rows(path, rows, model):
    schema = pa.schema([(f.name, pa.int32() if f.type is int else pa.string())
                        for f in fields(model)])
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        rows = iter(rows)
        while batch := list(islice(rows, 1024)):
            columns = list(zip(*(astuple(row) for row in batch)))
            writer.write_table(pa.Table.from_arrays(columns, schema=schema))


def iter_ids(root):
    file = pq.ParquetFile(Path(root) / "corpus/docs.parquet")
    for batch in file.iter_batches(columns=["doc_id"]):
        yield from batch.column(0).to_pylist()


def read_rows(path, model):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            yield model(**row)


def iter_docs(root):
    return read_rows(Path(root) / "corpus/docs.parquet", Doc)


def load_split(root, split="dev3"):
    path = Path(root) / "corpus"
    queries = [q for q in read_rows(path / "queries.parquet", Query) if q.split == split]
    if not queries:
        raise ValueError(f"Unknown split: {split}")
    gold = {q.query_id: set() for q in queries}
    for rel in read_rows(path / "qrels.parquet", Qrel):
        if rel.query_id in gold and rel.relevance > 0:
            gold[rel.query_id].add(rel.doc_id)
    if not all(gold.values()):
        raise ValueError("Missing positive qrels")
    return queries, gold
