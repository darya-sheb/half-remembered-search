import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from tot_search.contracts import Variant
from tot_search.ranking.rrf import rrf


def read_traces(path):
    with Path(path).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    traces = {row["query_id"]: row for row in rows}
    if len(traces) != len(rows):
        raise ValueError("Duplicate query in reference trace")
    return traces


def depth_plan(traces, queries):
    if set(traces) != {query.query_id for query in queries}:
        raise ValueError("Reference trace and dev query IDs differ")
    plan = {}
    for query_id, row in traces.items():
        branches = row["branches"]
        if len(branches) != 2 or {branch["source"] for branch in branches} != {"bm25", "dense"}:
            raise ValueError("Expected exactly one BM25 and one dense branch")
        depths = {branch["requested_k"] for branch in branches}
        if len(depths) != 1 or not depths <= {100, 200, 300}:
            raise ValueError("Reference must use matching raw_deep branch depths")
        plan[query_id] = depths.pop()
    return plan


def union_ids(trace):
    return {hit["doc_id"] for branch in trace["branches"] for hit in branch["hits"]}


def compare_candidates(gold, reference, current, *, cohort=None):
    query_ids = set(gold) if cohort is None else set(cohort)
    if not query_ids <= reference.keys() or not query_ids <= current.keys():
        raise ValueError("Missing queries in candidate comparison")
    result = {"queries": len(query_ids), "union_gained": [], "union_lost": [],
              "top100_gained": [], "top100_lost": [], "relevant_pairs_gained": 0,
              "relevant_pairs_lost": 0}
    for query_id in sorted(query_ids):
        relevant = gold[query_id]
        before = union_ids(reference[query_id]) & relevant
        after = union_ids(current[query_id]) & relevant
        result["relevant_pairs_gained"] += len(after - before)
        result["relevant_pairs_lost"] += len(before - after)
        if after and not before:
            result["union_gained"].append(query_id)
        if before and not after:
            result["union_lost"].append(query_id)
        before_top = set(reference[query_id]["final_ranks"]) & relevant
        after_top = set(current[query_id]["final_ranks"]) & relevant
        if after_top and not before_top:
            result["top100_gained"].append(query_id)
        if before_top and not after_top:
            result["top100_lost"].append(query_id)
    for field in ("union_gained", "union_lost", "top100_gained", "top100_lost"):
        result[field + "_count"] = len(result[field])
    return result


def missed_queries(gold, traces):
    return sorted(query_id for query_id, relevant in gold.items() if not union_ids(traces[query_id]) & relevant)


class DenseQueryExperiment:
    def __init__(self, bm25, dense, *, mode, depths, store=None, generator=None, replay=False):
        if mode not in {"control", "llm_rewrite", "hyde"}:
            raise ValueError("Unknown LLM query experiment mode")
        if mode != "control" and (store is None or generator is None):
            raise ValueError("LLM modes require a generator and response store")
        self.bm25, self.dense = bm25, dense
        self.mode, self.depths = mode, depths
        self.store, self.generator, self.replay = store, generator, replay
        self.last_trace = {}

    def retrieve(self, query):
        depth = self.depths[query.query_id]
        started = perf_counter()
        generated = None
        dense_text = query.text
        if self.mode != "control":
            generated = self.store.get(query.query_id, query.text, self.mode,
                                       self.generator, replay=self.replay)
            dense_text = generated["text"]
        search_started = perf_counter()
        variants = [Variant(query.query_id + ":bm25", "raw", query.text),
                    Variant(query.query_id + ":dense", self.mode, dense_text)]
        branches = []
        rankings = []
        for source, retrieve, variant in (("bm25", self.bm25, variants[0]),
                                          ("dense", self.dense, variants[1])):
            hits = list(retrieve(variant, depth))
            if (len(hits) > depth or len({h.doc_id for h in hits}) != len(hits)
                    or any(h.rank != rank for rank, h in enumerate(hits, 1))):
                raise ValueError("Branch returned invalid candidates or ranks")
            rankings.append(hits)
            branches.append(dict(source=source, variant_id=variant.variant_id,
                                 requested_k=depth, hits=[asdict(hit) for hit in hits]))
        ids = {hit.doc_id for hits in rankings for hit in hits}
        fused = rrf(rankings, k=len(ids), constant=60, variant_id=query.query_id)
        hits = fused[:100]
        finished = perf_counter()
        self.last_trace = dict(
            query_id=query.query_id, candidates=len(hits), ms=(finished - started) * 1000,
            retrieval_ms=(finished - search_started) * 1000,
            generation_ms=generated["generation_ms"] if generated else 0,
            service_ms=(finished - started) * 1000 if not self.replay else None,
            generation_source="replay" if self.replay and generated else "live" if generated else "none",
            generation_key=generated["key"] if generated else None,
            variants=[asdict(variant) for variant in variants], branches=branches,
            rrf_ranks={hit.doc_id: hit.rank for hit in fused},
            final_ranks={hit.doc_id: hit.rank for hit in hits}, searches=2,
            retrieved_candidates=sum(map(len, rankings)), unique_candidates=len(ids),
        )
        return hits
