from dataclasses import asdict, replace

from tot_search.contracts import Variant
from tot_search.ranking.rrf import rrf
from tot_search.text.query import rewrite


class Pipeline:
    def __init__(self, bm25=None, dense=None, mode="hybrid", query_mode="raw", depth=100, rrf_constant=60,
                 *, branch_weights=None):
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError("Unknown retrieval mode")
        if query_mode not in {"raw", "clean", "multi", "raw_deep"}:
            raise ValueError("Unknown query mode")
        if depth <= 0 or rrf_constant < 0:
            raise ValueError("Invalid retrieval depth or RRF constant")
        branches = {"bm25": bm25, "dense": dense}
        names = ("bm25", "dense") if mode == "hybrid" else (mode,)
        self.branches = {name: branches[name] for name in names}
        if not all(callable(branch) for branch in self.branches.values()):
            raise ValueError("Pass a retrieve(variant, k) callable for each selected branch")
        self.mode, self.query_mode = mode, query_mode
        self.depth, self.rrf_constant = depth, rrf_constant
        self.branch_weights = tuple(branch_weights) if branch_weights is not None else (1,) * len(names)
        if len(self.branch_weights) != len(names):
            raise ValueError("Expected one RRF weight per retrieval branch")
        self.last_trace = {}

    def retrieve(self, variant, k=100):
        self.last_trace = dict(variants=[], branches=[], rrf_ranks={}, final_ranks={},
                               searches=0, retrieved_candidates=0, unique_candidates=0)
        if k <= 0 or not variant.text.strip():
            return []
        depth = max(self.depth, k)
        if self.query_mode == "raw":
            variants = [variant]
        else:
            rewritten = rewrite(variant.text)
            distinct, seen = [], set()
            for rewritten_variant in rewritten:
                key = " ".join(rewritten_variant.text.split())
                if key not in seen:
                    distinct.append(rewritten_variant)
                    seen.add(key)
            if self.query_mode == "clean":
                selected = [rewritten[1]]
            elif self.query_mode == "multi":
                selected = distinct
            else:
                depth *= len(distinct)
                selected = [rewritten[0]]
            variants = [Variant(variant.variant_id if v.kind == "raw" else f"{variant.variant_id}:{v.kind}",
                                v.kind, v.text) for v in selected]
        rankings, traces, ids = [], [], set()
        for query in variants:
            for source, retrieve in self.branches.items():
                hits = list(retrieve(query, depth))
                if len(hits) > depth or len({h.doc_id for h in hits}) != len(hits):
                    raise ValueError("Invalid number of unique branch candidates")
                if any(h.rank != rank for rank, h in enumerate(hits, 1)):
                    raise ValueError("Branch ranks must start at one and be consecutive")
                rankings.append(hits)
                ids.update(h.doc_id for h in hits)
                traces.append(dict(source=source, variant_id=query.variant_id, requested_k=depth,
                                   hits=[asdict(h) for h in hits]))
        if len(rankings) == 1:
            hits = [replace(h, variant_id=variant.variant_id) for h in rankings[0][:k]]
            ranks = {}
        else:
            fused = rrf(rankings, k=len(ids), constant=self.rrf_constant, variant_id=variant.variant_id,
                        weights=self.branch_weights * len(variants))
            ranks = {h.doc_id: h.rank for h in fused}
            hits = fused[:k]
        self.last_trace = dict(variants=[asdict(v) for v in variants], branches=traces, rrf_ranks=ranks,
                               final_ranks={h.doc_id: h.rank for h in hits}, searches=len(rankings),
                               retrieved_candidates=sum(map(len, rankings)), unique_candidates=len(ids))
        return hits

    def __call__(self, variant, k=100):
        return self.retrieve(variant, k)
