from statistics import mean


def evaluate(gold, runs):
    if not gold or not all(gold.values()):
        raise ValueError("Expected positive qrels for each query")
    if runs.keys() - gold.keys():
        raise ValueError("Unknown query IDs")
    ranks = []
    for qid, relevant in gold.items():
        ids = runs.get(qid, [])
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate document for {qid}")
        rank = next((i for i, doc_id in enumerate(ids, 1) if doc_id in relevant), float("inf"))
        ranks.append(rank)
    return {
        "MRR@10": mean(1 / rank if rank <= 10 else 0 for rank in ranks),
        "Success@10": mean(rank <= 10 for rank in ranks),
        "Success@100": mean(rank <= 100 for rank in ranks),
    }


def ann_recall(exact, approx, k=100):
    if not exact or k <= 0 or any(len(ids) == 0 for ids in exact.values()):
        raise ValueError("Expected nonempty exact results and positive k")
    scores = []
    for qid, ids in exact.items():
        expected = set(ids[:k])
        scores.append(len(expected.intersection(approx.get(qid, [])[:k])) / len(expected))
    return mean(scores)
