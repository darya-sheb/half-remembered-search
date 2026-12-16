import json
import platform
import sys
from statistics import mean
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from tot_search.contracts import Variant
from tot_search.data.corpus import iter_ids, load_split
from tot_search.evaluation.benchmark import peak_mb, percentiles
from tot_search.evaluation.metrics import evaluate


def run(root, retrieve, output, split="dev3", config=None, *, progress=False):
    root, output = Path(root), Path(output)
    manifest = json.loads((root / "corpus/manifest.json").read_text())
    queries, gold = load_split(root, split)
    output.mkdir(parents=True, exist_ok=False)
    retrieve(Variant("raw", "raw", queries[0].text), 100)
    runs, times, counts = {}, [], []
    owner = getattr(retrieve, "__self__", retrieve)
    with (output / "run.jsonl").open("w", encoding="utf-8") as file, (output / "trace.jsonl").open("w", encoding="utf-8") as trace:
        for i, query in enumerate(queries, 1):
            start = perf_counter()
            hits = list(retrieve(Variant("raw", "raw", query.text), 100))
            ms = (perf_counter() - start) * 1000
            times.append(ms)
            runs[query.query_id] = [hit.doc_id for hit in hits]
            for rank, hit in enumerate(hits, 1):
                if hit.rank != rank or rank > 100:
                    raise ValueError(f"Invalid rank for {query.query_id}")
                print(json.dumps(dict(query_id=query.query_id, **asdict(hit))), file=file)
            details = getattr(owner, "last_trace", None)
            row = dict(query_id=query.query_id, candidates=len(hits), ms=ms)
            if details:
                if row.keys() & details.keys():
                    raise ValueError("Retrieval details cannot replace existing trace fields")
                row.update(details)
                counts.append({key: details[key] for key in
                               ("searches", "retrieved_candidates", "unique_candidates") if key in details})
            print(json.dumps(row), file=trace, flush=True)
            if progress and (i == 1 or i % 50 == 0 or i == len(queries)):
                print(f"{split}: {i}/{len(queries)}", file=sys.stderr, flush=True)
    latency = percentiles(times)
    stats = dict(evaluate(gold, runs), queries=len(queries), split=split, k=100,
                 query_p50_ms=latency["p50"], query_p95_ms=latency["p95"],
                 peak_ram_query_mb=peak_mb(), stage="retrieve", warmup=1,
                 version=manifest["version"], id_sha256=manifest["id_sha256"],
                 docs=manifest["docs"], platform=platform.platform(), config=config)
    if counts:
        for key in ("searches", "retrieved_candidates", "unique_candidates"):
            if all(key in row for row in counts):
                stats[f"{key}_mean"] = mean(row[key] for row in counts)
    unknown = {doc_id for ids in runs.values() for doc_id in ids}
    unknown.difference_update(iter_ids(root))
    if unknown:
        raise ValueError(f"Unknown doc_id: {next(iter(unknown))}")
    (output / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
