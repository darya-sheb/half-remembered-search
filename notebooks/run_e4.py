import argparse
import hashlib
import heapq
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from tot_search.contracts import Hit
from tot_search.data.corpus import iter_docs, iter_ids, load_split
from tot_search.data.sampling import id_hash
from tot_search.evaluation.benchmark import disk_mb, peak_mb, percentiles
from tot_search.evaluation.metrics import evaluate
from tot_search.ranking.topics import TopicModel, rerank, topic_text


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_pool(root, path):
    manifest = read_json(root / "corpus/manifest.json")
    pool = read_json(path)
    queries, gold = load_split(root, "dev3")
    if any(pool.get(key) != manifest[key] for key in ("version", "id_sha256")):
        raise ValueError("Pool and corpus versions differ")
    if pool.get("split") != "dev3" or pool.get("k") != 100:
        raise ValueError("Expected dev3 top-100 pool")
    if pool.get("config", {}).get("source") != "hybrid" or pool["config"].get("query_mode") != "raw":
        raise ValueError("Expected the raw E1 hybrid pool")
    runs = pool["runs"]
    if set(runs) != set(gold):
        raise ValueError("Pool query IDs differ from dev3")
    for ids in runs.values():
        if len(ids) > 100 or any(not isinstance(d, str) or not d for d in ids) or len(set(ids)) != len(ids):
            raise ValueError("Invalid candidate list")
    return manifest, pool, queries, gold


def prepare(args):
    manifest, pool, queries, _ = load_pool(args.root, args.pool)
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    ids = list(iter_ids(args.root))
    if id_hash(ids) != manifest["id_sha256"]:
        raise ValueError("Corpus IDs differ from manifest")
    wanted = {d for ids in pool["runs"].values() for d in ids}
    sample_ids = heapq.nsmallest(args.sample_size, ids,
                                key=lambda d: hashlib.sha256(f"42:{d}".encode()).digest()) if not args.model else []
    needed = wanted | set(sample_ids)
    docs = {d.doc_id: d for d in iter_docs(args.root) if d.doc_id in needed}
    candidates = sorted((d for d in docs.values() if d.doc_id in wanted), key=lambda d: d.doc_id)
    if {d.doc_id for d in candidates} != wanted:
        raise ValueError("Candidate texts are missing from corpus")
    train_time = 0.0
    if args.model:
        model = TopicModel.load(args.model)
    else:
        sample = [docs[d] for d in sample_ids]
        model = TopicModel(n_topics=args.n_topics)
        train_start = perf_counter()
        model.fit(topic_text(d, model.intro_chars) for d in sample)
        train_time = perf_counter() - train_start
        write_json(args.output / "train_ids.json", [d.doc_id for d in sample])
    model.save(args.output / "topics.joblib")
    np.save(args.output / "candidate_vectors.npy", model.transform_docs(candidates))
    np.save(args.output / "query_vectors.npy", model.transform(q.text for q in queries))
    write_json(args.output / "candidate_ids.json", [d.doc_id for d in candidates])
    write_json(args.output / "query_ids.json", [q.query_id for q in queries])
    write_json(args.output / "pool.json", pool)
    stats = dict(version=manifest["version"], id_sha256=manifest["id_sha256"], docs=manifest["docs"],
                 split="dev3", queries=len(queries), candidates=len(candidates), n_topics=model.n_topics,
                 train_sample_size=len(sample) if not args.model else None,
                 train_time_s=train_time, prepare_time_s=perf_counter() - start,
                 peak_ram_build_mb=peak_mb(), model_disk_mb=disk_mb(args.output / "topics.joblib"),
                 candidate_vectors_disk_mb=disk_mb(args.output / "candidate_vectors.npy"),
                 pool_sha256=hashlib.sha256(args.pool.read_bytes()).hexdigest(),
                 reused_model=str(args.model) if args.model else None,
                 threads=args.threads, platform=platform.platform(), intro_chars=model.intro_chars,
                 max_features=model.vectorizer.max_features, nmf=model.nmf.get_params(),
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes() +
                     (Path(__file__).resolve().parents[1] / "src/tot_search/ranking/topics.py").read_bytes()).hexdigest(),
                 packages={p: importlib.metadata.version(p) for p in ("numpy", "scikit-learn", "joblib")})
    write_json(args.output / "prepare.json", stats)


def measure(args):
    _, pool, queries, gold = load_pool(args.root, args.output / "pool.json")
    doc_ids = read_json(args.output / "candidate_ids.json")
    vectors = dict(zip(doc_ids, np.load(args.output / "candidate_vectors.npy")))
    query_ids = read_json(args.output / "query_ids.json")
    qvectors = dict(zip(query_ids, np.load(args.output / "query_vectors.npy")))
    target = args.output / f"weight_{args.weight:g}"
    target.mkdir(exist_ok=False)
    def apply(query):
        hits = [Hit(doc_id, rank, -float(rank), "rrf", "raw")
                for rank, doc_id in enumerate(pool["runs"][query.query_id], 1)]
        return rerank(hits, qvectors[query.query_id], vectors, args.weight)
    apply(queries[0])
    runs, times = {}, []
    with (target / "run.jsonl").open("w", encoding="utf-8") as file:
        for query in queries:
            start = perf_counter()
            hits = apply(query)
            times.append((perf_counter() - start) * 1000)
            runs[query.query_id] = [h.doc_id for h in hits]
            if set(runs[query.query_id]) != set(pool["runs"][query.query_id]):
                raise ValueError("Reranking changed the candidate pool")
            for hit in hits:
                print(json.dumps(dict(query_id=query.query_id, **asdict(hit))), file=file)
    latency = percentiles(times)
    stats = dict(evaluate(gold, runs), weight=args.weight, query_p50_ms=latency["p50"],
                 query_p95_ms=latency["p95"], peak_ram_query_mb=peak_mb(), warmup=1,
                 stage="rerank cached topic vectors and create hits", cache="topic vectors only",
                 baseline_score="negative saved RRF rank; original fusion scores are not in the pool")
    write_json(target / "metrics.json", stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--n-topics", type=int, default=32)
    parser.add_argument("--sample-size", type=int, default=10000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--phase", choices=["prepare", "measure"])
    parser.add_argument("--weight", type=float, default=0)
    args = parser.parse_args()
    if args.threads < 1 or args.sample_size < 1 or args.n_topics < 1:
        parser.error("Expected positive threads, sample-size and n-topics")
    if args.phase == "prepare":
        prepare(args)
    elif args.phase == "measure":
        measure(args)
    else:
        if not args.pool:
            parser.error("--pool is required")
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
                   MKL_NUM_THREADS=str(args.threads), TOKENIZERS_PARALLELISM="false")
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
        subprocess.run(command + ["--phase", "prepare"], env=env, check=True)
        rows = []
        for weight in (0, 0.1, 0.25):
            subprocess.run(command + ["--phase", "measure", "--weight", str(weight)], env=env, check=True)
            rows.append(read_json(args.output / f"weight_{weight:g}/metrics.json"))
        selected = max(rows, key=lambda row: (row["MRR@10"], row["Success@10"], -row["weight"]))
        summary = dict(read_json(args.output / "prepare.json"), results=rows,
                       selected_weight=selected["weight"], selection="dev3 MRR@10, Success@10, lower weight")
        write_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
