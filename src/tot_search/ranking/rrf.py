from collections import defaultdict
from math import fsum, isfinite

from tot_search.contracts import Hit


def rrf(rankings, k=100, constant=60, variant_id="rrf", *, weights=None):
    if constant < 0:
        raise ValueError("Expected a nonnegative RRF constant")
    if k <= 0:
        return []
    rankings = list(rankings)
    weights = [1] * len(rankings) if weights is None else list(weights)
    if len(weights) != len(rankings) or any(not isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Expected one positive finite RRF weight per ranking")
    contributions = defaultdict(list)
    for hits, weight in zip(rankings, weights):
        seen = set()
        for hit in hits:
            if not isinstance(hit.doc_id, str) or not hit.doc_id or hit.rank < 1:
                raise ValueError("Expected string document IDs and positive ranks")
            if hit.doc_id in seen:
                raise ValueError("Duplicate document in one RRF input list")
            seen.add(hit.doc_id)
            contributions[hit.doc_id].append(weight / (constant + hit.rank))
    ranked = sorted(((doc_id, fsum(values)) for doc_id, values in contributions.items()),
                    key=lambda row: (-row[1], row[0]))[:k]
    return [Hit(doc_id, rank, score, "rrf", variant_id)
            for rank, (doc_id, score) in enumerate(ranked, 1)]
