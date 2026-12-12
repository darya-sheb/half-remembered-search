import gzip
import hashlib
import json
from contextlib import closing
from pathlib import Path

import pytest

from tot_search.contracts import Hit, Qrel, Variant
from tot_search.data.corpus import iter_docs, load_split, write_rows
from tot_search.data.sampling import pilot, prepare, select_ids, validate
from tot_search.evaluation.benchmark import percentiles
from tot_search.evaluation.metrics import ann_recall, evaluate
from tot_search.evaluation.runner import run
from tot_search.retrieval.bm25 import BM25, build


@pytest.fixture
def corpus(tmp_path):
    for split, qid, doc_id in [("dev3", "01", "09"), ("test", 2, "08")]:
        row = json.dumps({"query_id": qid, "query": "piano"})
        (tmp_path / f"{split}-2025-queries.jsonl").write_text(row)
        (tmp_path / f"{split}-2025-qrel.txt").write_text(f"{qid} 0 {doc_id} 1\n")
    ids = [f"0{i}" for i in reversed(range(10))]
    for name in ("offsets", "corpus"):
        with gzip.open(tmp_path / f"trec-tot-2025-{name}.jsonl.gz", "wt") as file:
            for doc_id in ids:
                row = dict(id=doc_id, title="Piano", url="https://example.org/" + doc_id, text="concerto")
                print(json.dumps(row), file=file)
    root = tmp_path / "full"
    prepare(tmp_path, root, size=6)
    return root


def test_sample():
    ids = ["01", "1", "4", "17", "20", "3"]
    gold = {"01"}
    expected = sorted(ids[1:], key=lambda d: hashlib.sha256(f"7:{d}".encode()).digest())
    assert select_ids(reversed(ids), gold, 3, 7) == gold | set(expected[:2])
    with pytest.raises(ValueError):
        select_ids(ids, gold, 10, 7)


def test_splits(corpus, tmp_path):
    small = tmp_path / "pilot"
    pilot(corpus, small, size=3)
    assert validate(small)["coverage"] == 1
    assert {d.doc_id for d in iter_docs(small)} < {d.doc_id for d in iter_docs(corpus)}
    assert load_split(small)[1] == {"01": {"09"}}
    assert load_split(corpus, "test")[1] == {"2": {"08"}}
    with pytest.raises(ValueError):
        load_split(small, "test")
    with pytest.raises(FileExistsError):
        pilot(corpus, small, size=3)


def test_index(corpus):
    build(corpus)
    with closing(BM25(corpus)) as engine:
        for text in ['"piano" OR * (NOT) -', "concerto"]:
            hits = engine.retrieve(Variant("v", "clean", text), 3)
            assert [h.rank for h in hits] == [1, 2, 3]
            assert [h.doc_id for h in hits] == sorted(d.doc_id for d in iter_docs(corpus))[:3]
            assert all(h.variant_id == "v" for h in hits)
        assert engine.retrieve(Variant("v", "raw", " ... !")) == []
        assert engine.page("09") == ("Piano", "https://example.org/09")
    manifest = corpus / "corpus/manifest.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), id_sha256="wrong")))
    with pytest.raises(ValueError):
        BM25(corpus)
    with pytest.raises(ValueError):
        validate(corpus)


def test_metrics():
    gold = {str(i): {"a", "b"} for i in range(5)}
    runs = {str(i): [str(j) for j in range(rank - 1)] + ["b"]
            for i, rank in enumerate([1, 10, 100, 101])}
    assert evaluate(gold, runs) == {"MRR@10": 0.22, "Success@10": 0.4, "Success@100": 0.6}
    assert ann_recall({"q": [1, 2, 3]}, {"q": [2, 3, 1]}, 2) == 0.5
    assert percentiles(range(1, 101))["p95"] == 95
    with pytest.raises(ValueError):
        evaluate(gold, {"1": ["a", "a"]})


def test_fixture(tmp_path):
    root = Path(__file__).parents[1] / "data/fixture"
    assert validate(root)["gold_docs"] == 6
    pilot(root, tmp_path, size=30)
    build(tmp_path)
    output = tmp_path / "run"
    with closing(BM25(tmp_path)) as engine:
        stats = run(tmp_path, engine.retrieve, output)
    assert stats["Success@10"] == 1
    assert len((output / "trace.jsonl").read_text().splitlines()) == 6
    assert (output / "run.jsonl").stat().st_size
    assert json.loads((output / "metrics.json").read_text()) == stats


def test_missing_gold(corpus):
    path = corpus / "corpus/qrels.parquet"
    write_rows(path, [Qrel("01", "missing", 1), Qrel("2", "08", 1)], Qrel)
    with pytest.raises(ValueError, match="missing documents"):
        validate(corpus)


def test_held_out_split(corpus, tmp_path):
    build(corpus)
    output = tmp_path / "test-run"
    with closing(BM25(corpus)) as engine:
        stats = run(corpus, engine.retrieve, output, split="test")
    assert stats["queries"] == 1
    assert stats["split"] == "test"
    lines = (output / "run.jsonl").read_text().splitlines()
    assert {json.loads(line)["query_id"] for line in lines} == {"2"}


def test_unknown_doc(corpus, tmp_path):
    def retrieve(variant, k):
        return [Hit("unknown", 1, 1.0, "dense", variant.variant_id)]

    with pytest.raises(ValueError, match="Unknown doc_id"):
        run(corpus, retrieve, tmp_path / "bad-run")
