from collections import defaultdict
from math import fsum

from tot_search.contracts import Hit


def rrf(rankings, k=100, constant=60, variant_id="rrf"):
    if constant < 0:
        raise ValueError("Expected a nonnegative RRF constant")
    if k <= 0:
        return []
    contributions = defaultdict(list)
    for hits in rankings:
        seen = set()
        for hit in hits:
            if not isinstance(hit.doc_id, str) or not hit.doc_id or hit.rank < 1:
                raise ValueError("Expected string document IDs and positive ranks")
            if hit.doc_id in seen:
                raise ValueError("Duplicate document in one RRF input list")
            seen.add(hit.doc_id)
            contributions[hit.doc_id].append(1 / (constant + hit.rank))
    ranked = sorted(((doc_id, fsum(values)) for doc_id, values in contributions.items()),
                    key=lambda row: (-row[1], row[0]))[:k]
    return [Hit(doc_id, rank, score, "rrf", variant_id)
            for rank, (doc_id, score) in enumerate(ranked, 1)]
