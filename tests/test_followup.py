import pytest

from tot_search.contracts import Query
from tot_search.text.llm import validate_variants


def test_variants_join_by_id_and_preserve_duplicate_texts():
    queries = [Query("01", "dev3", "raw"), Query("1", "dev3", "raw")]
    rows = [dict(query_id=q.query_id, llm_rewrite="A film, not a series.", hyde="An unnamed film.") for q in queries]
    assert validate_variants(reversed(rows), queries) == {
        "raw": dict(llm_rewrite="A film, not a series.", hyde="An unnamed film.")}
    rows[1]["hyde"] = "A different description."
    with pytest.raises(ValueError, match="Identical"):
        validate_variants(rows, queries)


@pytest.mark.parametrize("failure", ["duplicate", "unknown", "missing", "empty", "long"])
def test_variants_validation_rejects_incomplete_or_invalid_exports(failure):
    queries = [Query("01", "dev3", "raw")]
    rows = [dict(query_id="01", llm_rewrite="A film.", hyde="An unnamed film.")]
    if failure == "duplicate":
        rows.append(rows[0].copy())
    elif failure == "unknown":
        rows[0]["query_id"] = "another"
    elif failure == "missing":
        rows = []
    elif failure == "empty":
        rows[0]["llm_rewrite"] = " "
    else:
        rows[0]["hyde"] = "word " * 81
    with pytest.raises(ValueError):
        validate_variants(rows, queries)
