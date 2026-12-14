import numpy as np
import pytest

from tot_search.contracts import Doc, Hit
from tot_search.ranking.topics import TopicModel, rerank
from tot_search.text.chunking import build_fixed_chunks, build_recursive_chunks, get_tokenizer


@pytest.mark.parametrize("build", [build_fixed_chunks, build_recursive_chunks])
def test_chunk_token_budget_and_coverage(build):
    tokenizer = get_tokenizer()
    text = " ".join(["apple banana orange."] * 100) + " zebra"
    docs = [Doc("001", "Fruit", "u", text), Doc("002", "Empty", "u", "")]
    chunks, stats = build(docs, tokenizer, max_tokens=48, overlap=8, max_doc_tokens=1000)
    assert stats["total_docs"] == 2
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.n_tokens == len(tokenizer.encode(c.text)) <= 48 for c in chunks)
    assert all(c.text.startswith("fruit") for c in chunks if c.doc_id == "001")
    assert "zebra" in " ".join(c.text for c in chunks)
    assert {c.doc_id for c in chunks} == {"001", "002"}


def test_recursive_prefers_paragraph_boundaries():
    doc = Doc("001", "Title", "u", "apple " * 18 + "\n\n" + "banana " * 40)
    fixed, _ = build_fixed_chunks([doc], max_tokens=32, overlap=4)
    recursive, _ = build_recursive_chunks([doc], max_tokens=32, overlap=4)
    assert "banana" in fixed[0].text
    assert "banana" not in recursive[0].text
    assert "banana" in recursive[-1].text


@pytest.mark.parametrize("build", [build_fixed_chunks, build_recursive_chunks])
def test_chunk_source_limit_and_long_title(build):
    chunks, stats = build([Doc("01", "title " * 500, "u", "body " * 1000)],
                          max_tokens=48, overlap=8, max_doc_tokens=70)
    assert stats["truncated_docs"] == 1
    assert len(chunks) < 80
    assert all(c.n_tokens <= 48 for c in chunks)
    with pytest.raises(ValueError):
        build([], max_tokens=32, overlap=32)


def test_topic_model_save_load_and_oov(tmp_path):
    model = TopicModel(n_topics=2).fit([
        "apple banana orange fruit", "banana lemon fruit garden", "orange apple lemon tree",
        "planet orbit star space", "rocket space moon planet", "moon star astronomy orbit",
    ])
    vectors = model.transform(["banana fruit", "planet space", "zzzzqqqq"])
    assert np.allclose(np.linalg.norm(vectors[:2], axis=1), 1)
    assert not vectors[2].any()
    model.save(tmp_path / "topics.joblib")
    assert np.allclose(TopicModel.load(tmp_path / "topics.joblib").transform(["banana fruit"]), vectors[:1])


def test_topic_rank_formula_and_pool_preservation():
    hits = [Hit(str(i), i, 1 / i, "rrf", "raw") for i in range(1, 21)]
    vectors = {h.doc_id: np.array([int(h.doc_id) / 100, 1.]) for h in hits}
    vectors["3"] = np.array([1., 0.])
    result = rerank(hits, [1., 0.], vectors, weight=0.25)
    assert result[0].doc_id == "3"
    assert {h.doc_id for h in result} == set(vectors)
    assert [h.rank for h in result] == list(range(1, 21))
    assert rerank(hits, [0., 0.], {}, weight=0.25) == hits
    assert rerank(hits, [1., 0.], {}, weight=0) == hits
