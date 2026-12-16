import json
from contextlib import closing
from pathlib import Path

import pytest

from tot_search.contracts import Hit, Variant
from tot_search.data.corpus import iter_ids
from tot_search.data.sampling import pilot
from tot_search.evaluation.runner import run
from tot_search.pipeline import Pipeline
from tot_search.ranking.rrf import rrf
from tot_search.retrieval.bm25 import BM25, build
from tot_search.text.query import rewrite


def test_rrf_uses_ranks_and_deterministic_string_ties():
    first = [Hit("01", 1, -1e9, "bm25", "v"), Hit("1", 2, -1, "bm25", "v")]
    second = [Hit("1", 1, 100, "dense", "v"), Hit("01", 2, 1, "dense", "v")]
    hits = rrf([first, second])
    assert [h.doc_id for h in hits] == ["01", "1"]
    assert [h.rank for h in hits] == [1, 2]
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert rrf([second, first]) == hits
    assert rrf([first], k=1)[0].doc_id == "01"
    assert rrf([[], []]) == []
    with pytest.raises(ValueError, match="Duplicate"):
        rrf([first + first])


@pytest.mark.parametrize("title", ['"Not 1999"', '“I Am Not There”', "'I'm Not There'"])
def test_rewrite_preserves_quotes_names_negation_and_raw(title):
    text = f"Hi, I'm looking for {title} with Keanu Reeves, not Tom Cruise. Thanks in advance.  "
    variants = rewrite(text)
    assert variants[0] == Variant("raw", "raw", text)
    for variant in variants[1:]:
        assert title in variant.text
        assert "Keanu Reeves" in variant.text
        assert "not Tom Cruise" in variant.text
        assert "looking for" not in variant.text
        assert "Thanks in advance" not in variant.text


def test_relaxed_only_removes_explicitly_uncertain_unquoted_year():
    variants = rewrite('A French film around 1999 called "Maybe 1999"')
    assert variants[1].text == 'A French film around 1999 called "Maybe 1999"'
    assert variants[2].text == 'A French film called "Maybe 1999"'
    assert rewrite("A film released in 1999")[2].text == "A film released in 1999"
    assert rewrite("A film not around 1999")[2].text == "A film not around 1999"
    assert rewrite("around 1999")[2].text == "around 1999"


def test_pipeline_modes_depth_control_and_duplicate_variants():
    calls = []

    def branch(variant, k):
        calls.append((variant.kind, k))
        return [Hit(str(i), i + 1, 42.0, "stub", variant.variant_id) for i in range(k)]

    query = Variant("q", "raw", "I'm looking for a film around 1999")
    multi = Pipeline(branch, branch, query_mode="multi")
    assert len(multi.retrieve(query)) == 100
    assert calls == [(kind, 100) for kind in ("raw", "clean", "relaxed") for _ in range(2)]
    assert multi.last_trace["retrieved_candidates"] == 600
    assert len(multi.last_trace["rrf_ranks"]) == 100
    calls.clear()
    deep = Pipeline(branch, branch, query_mode="raw_deep")
    assert len(deep.retrieve(query)) == 100
    assert calls == [("raw", 300), ("raw", 300)]
    assert deep.last_trace["retrieved_candidates"] == 600
    calls.clear()
    multi.retrieve(Variant("q", "raw", "British television series"))
    assert calls == [("raw", 100), ("raw", 100)]
    calls.clear()
    multi.retrieve(Variant("q", "raw", "British\n  television series  "))
    assert calls == [("raw", 100), ("raw", 100)]
    calls.clear()
    deep.retrieve(Variant("q", "raw", "British\n  television series  "))
    assert calls == [("raw", 100), ("raw", 100)]
    single = Pipeline(bm25=branch, mode="bm25")
    assert single.retrieve(query, 1)[0] == Hit("0", 1, 42.0, "stub", "q")
    calls.clear()
    assert single.retrieve(Variant("q", "raw", "  ")) == []
    assert calls == []
    assert single.last_trace["searches"] == 0


def test_weighted_pipeline_applies_weights_in_bm25_dense_order():
    def bm25(variant, k):
        return [Hit("z", 1, 0, "bm25", variant.variant_id)]

    def dense(variant, k):
        return [Hit("a", 1, 0, "dense", variant.variant_id)]

    query = Variant("q", "raw", "a film")
    assert Pipeline(bm25, dense).retrieve(query, 1)[0].doc_id == "a"
    weighted = Pipeline(bm25, dense, branch_weights=(2, 1))
    hits = weighted.retrieve(query, 2)
    assert [hit.doc_id for hit in hits] == ["z", "a"]
    assert hits[0].score == pytest.approx(2 / 61)


def test_pipeline_rejects_broken_branch_contract():
    def duplicate(variant, k):
        return [Hit("x", 1, 1.0, "stub", "v"), Hit("x", 2, 0.0, "stub", "v")]

    with pytest.raises(ValueError, match="unique"):
        Pipeline(bm25=duplicate, mode="bm25").retrieve(Variant("v", "raw", "text"))


def test_fixture_runner_preserves_fields_and_records_branch_rrf_ranks(tmp_path):
    fixture = Path(__file__).parents[1] / "data/fixture"
    root = tmp_path / "corpus"
    pilot(fixture, root, size=30)
    build(root)
    ids = sorted(iter_ids(root))

    def dense(variant, k):
        return [Hit(doc_id, rank, 1 / rank, "dense", variant.variant_id)
                for rank, doc_id in enumerate(ids[:k], 1)]

    output = tmp_path / "run"
    with closing(BM25(root, max_df=0.03)) as engine:
        pipeline = Pipeline(engine.retrieve, dense)
        stats = run(root, pipeline.retrieve, output, config={"source": "hybrid"})
    assert stats["queries"] == 6
    assert stats["Success@100"] == 1
    assert stats["searches_mean"] == 2
    assert stats["k"] == 100 and stats["split"] == "dev3"
    trace = [json.loads(line) for line in (output / "trace.jsonl").read_text().splitlines()]
    assert len(trace) == 6
    for row in trace:
        assert {"query_id", "candidates", "ms"} <= row.keys()
        assert len(row["branches"]) == row["searches"] == 2
        assert len(row["rrf_ranks"]) == row["unique_candidates"] == 30
        assert row["retrieved_candidates"] == sum(len(b["hits"]) for b in row["branches"])
        assert len(row["final_ranks"]) == row["candidates"]
