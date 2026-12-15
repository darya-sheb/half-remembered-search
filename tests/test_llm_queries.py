import io
import json
import urllib.error

import pytest

from tot_search.contracts import Hit, Query
from tot_search.evaluation.llm_queries import (
    DenseQueryExperiment, compare_candidates, depth_plan, missed_queries,
)
from tot_search.text.llm import ChatGenerator, GenerationStore, PROMPTS


def hits(ids, source="stub"):
    return [Hit(doc_id, rank, 1 / rank, source, "v") for rank, doc_id in enumerate(ids, 1)]


def trace(ids, top):
    return dict(branches=[dict(hits=[dict(doc_id=doc_id) for doc_id in ids])],
                final_ranks={doc_id: rank for rank, doc_id in enumerate(top, 1)})


@pytest.mark.parametrize("mode", ["control", "llm_rewrite", "hyde"])
def test_only_dense_text_changes_and_depth_is_fixed(tmp_path, mode):
    calls = []

    def branch(source):
        def retrieve(variant, k):
            calls.append((source, variant.text, k))
            return hits(["01", "1"], source)
        return retrieve

    class Generator:
        config = {"model": "test-model"}

        def generate(self, text, mode):
            assert text == "A film, not a television series, maybe around 1999"
            return dict(text="A possibly late-1990s film, not a television series.", generation_ms=12)

    query = Query("q", "dev3", "A film, not a television series, maybe around 1999")
    engine = DenseQueryExperiment(branch("bm25"), branch("dense"), mode=mode, depths={"q": 300},
                                  store=GenerationStore(tmp_path / "responses.jsonl"), generator=Generator())
    result = engine.retrieve(query)
    assert calls[0] == ("bm25", query.text, 300)
    assert calls[1] == ("dense", query.text if mode == "control" else
                       "A possibly late-1990s film, not a television series.", 300)
    assert [hit.doc_id for hit in result] == ["01", "1"]
    assert engine.last_trace["searches"] == 2
    assert engine.last_trace["service_ms"] >= engine.last_trace["retrieval_ms"]
    assert engine.last_trace["generation_ms"] == (0 if mode == "control" else 12)
    assert len(engine.last_trace["rrf_ranks"]) == 2


def test_saved_generations_are_bound_to_model_prompt_and_input(tmp_path, monkeypatch):
    calls = []

    def response(request, timeout):
        payload = json.loads(request.data)
        calls.append(payload)
        assert set(payload) == {"model", "temperature", "max_tokens", "messages"}
        assert payload["messages"][1] == dict(role="user", content="A film not set in 1999")
        return io.BytesIO(json.dumps(dict(choices=[dict(finish_reason="stop", message=dict(
            content="An unnamed film not set in 1999."))], model="resolved-model", usage=dict(total_tokens=42))).encode())

    monkeypatch.setattr("urllib.request.urlopen", response)
    generator = ChatGenerator("test-model", base_url="https://example.com/v1", api_key="test-key")
    path = tmp_path / "generations.jsonl"
    store = GenerationStore(path)
    original = store.get("q", "A film not set in 1999", "hyde", generator)
    assert original["response"]["usage"]["total_tokens"] == 42
    assert "test-key" not in path.read_text()
    replayed = GenerationStore(path).get("q", "A film not set in 1999", "hyde", generator, replay=True)
    assert replayed == original and len(calls) == 1
    with pytest.raises(FileExistsError):
        store.get("q", "A film not set in 1999", "hyde", generator)
    with pytest.raises(KeyError):
        store.get("q", "Another query", "hyde", generator, replay=True)
    changed = ChatGenerator("another-model", base_url="https://example.com/v1", api_key="test-key")
    with pytest.raises(KeyError):
        store.get("q", "A film not set in 1999", "hyde", changed, replay=True)
    monkeypatch.setitem(PROMPTS, "hyde", PROMPTS["hyde"] + " A changed prompt.")
    with pytest.raises(KeyError):
        store.get("q", "A film not set in 1999", "hyde", generator, replay=True)


def test_replay_does_not_report_live_service_latency(tmp_path):
    class Generator:
        config = {"model": "test-model"}

        def generate(self, text, mode):
            return dict(text="A rewritten film query", generation_ms=9000)

    store = GenerationStore(tmp_path / "responses.jsonl")
    store.get("q", "raw", "llm_rewrite", Generator())
    engine = DenseQueryExperiment(lambda v, k: hits(["a"]), lambda v, k: hits(["b"]),
        mode="llm_rewrite", depths={"q": 100}, store=store, generator=Generator(), replay=True)
    engine.retrieve(Query("q", "dev3", "raw"))
    assert engine.last_trace["service_ms"] is None
    assert engine.last_trace["generation_ms"] == 9000
    assert engine.last_trace["generation_source"] == "replay"


def test_candidate_recovery_is_separate_from_rrf_cutoff_and_multiple_gold():
    gold = {"new": {"g"}, "cutoff": {"g"}, "lost": {"g"}, "two": {"g", "h"}}
    before = {"new": trace(["x"], ["x"]), "cutoff": trace(["g", "x"], ["x"]),
              "lost": trace(["g"], ["g"]), "two": trace(["g", "h"], ["g"])}
    after = {"new": trace(["g", "x"], ["x"]), "cutoff": trace(["g"], ["g"]),
             "lost": trace(["x"], ["x"]), "two": trace(["h"], ["h"])}
    changes = compare_candidates(gold, before, after)
    assert changes["union_gained"] == ["new"]
    assert changes["union_lost"] == ["lost"]
    assert changes["top100_gained"] == ["cutoff"]
    assert changes["top100_lost"] == ["lost"]
    assert changes["relevant_pairs_lost"] == 2
    assert missed_queries(gold, before) == ["new"]
    cohort = compare_candidates(gold, before, after, cohort=["new"])
    assert cohort["queries"] == 1 and cohort["union_gained_count"] == 1
    assert cohort["top100_gained_count"] == 0


def test_depth_plan_rejects_mismatch_and_incomplete_queries():
    queries = [Query("q", "dev3", "raw")]
    reference = {"q": dict(branches=[dict(source=source, requested_k=200) for source in ("bm25", "dense")])}
    assert depth_plan(reference, queries) == {"q": 200}
    reference["q"]["branches"][1]["requested_k"] = 100
    with pytest.raises(ValueError):
        depth_plan(reference, queries)
    with pytest.raises(ValueError):
        depth_plan({}, queries)


@pytest.mark.parametrize("failure", ["empty", "http", "tls"])
def test_generation_failure_never_becomes_silent_raw_fallback(monkeypatch, failure):
    def response(request, timeout):
        if failure == "http":
            raise urllib.error.HTTPError("https://example.com", 401, "No access", {}, None)
        if failure == "tls":
            raise urllib.error.URLError("certificate has expired")
        choice = dict(finish_reason="length" if failure == "length" else "stop",
                      message=dict(content="" if failure == "empty" else "Incomplete"))
        return io.BytesIO(json.dumps(dict(choices=[choice])).encode())

    monkeypatch.setattr("urllib.request.urlopen", response)
    generator = ChatGenerator("test-model", base_url="https://example.com/v1", api_key="test-key")
    with pytest.raises((ValueError, RuntimeError)):
        generator.generate("A query", "llm_rewrite")


def test_length_finish_reason_is_recorded_and_bounded(monkeypatch):
    def response(request, timeout):
        choice = dict(finish_reason="length", message=dict(content="word " * 90))
        return io.BytesIO(json.dumps(dict(choices=[choice])).encode())

    monkeypatch.setattr("urllib.request.urlopen", response)
    generator = ChatGenerator("test-model", base_url="https://example.com/v1", api_key="test-key", max_words=80)
    row = generator.generate("A query", "hyde")
    assert row["api_truncated"] is True and row["finish_reason"] == "length"
    assert len(row["text"].split()) == 80


def test_rate_limit_retry_is_included_in_generation_time(monkeypatch):
    clock = [0.0]
    calls = []

    def response(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise urllib.error.HTTPError("https://example.com", 429, "Rate limit", {"Retry-After": "2"}, None)
        clock[0] += 0.1
        choice = dict(finish_reason="stop", message=dict(content="An unnamed film."))
        return io.BytesIO(json.dumps(dict(choices=[choice])).encode())

    monkeypatch.setattr("urllib.request.urlopen", response)
    monkeypatch.setattr("time.perf_counter", lambda: clock[0])
    monkeypatch.setattr("time.sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    generator = ChatGenerator("test-model", base_url="https://example.com/v1", api_key="test-key")
    row = generator.generate("A film", "hyde")
    assert row["attempts"] == 2
    assert row["generation_ms"] == pytest.approx(2100)


def test_generation_preserves_raw_text_but_bounds_search_text(monkeypatch):
    def response(request, timeout):
        choice = dict(finish_reason="stop", message=dict(content="word " * 90))
        return io.BytesIO(json.dumps(dict(choices=[choice])).encode())

    monkeypatch.setattr("urllib.request.urlopen", response)
    generator = ChatGenerator("test-model", base_url="https://example.com/v1", api_key="test-key", max_words=80)
    row = generator.generate("A query", "hyde")
    assert row["raw_words"] == 90 and row["postprocessed_words"] == 80
    assert len(row["text"].split()) == 80
    assert len(row["raw_text"].split()) == 90
