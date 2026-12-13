import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from tot_search.data.corpus import load_split
from tot_search.evaluation.benchmark import disk_mb
from tot_search.evaluation.runner import run
from tot_search.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("numpy", "pyarrow", "torch", "transformers", "sentence-transformers", "faiss-cpu")


def relative_path(path):
    path = Path(path)
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def code_hash():
    source = ROOT / "src/tot_search"
    names = ("contracts.py", "pipeline.py", "ranking/rrf.py", "text/query.py", "retrieval/bm25.py",
             "retrieval/dense.py", "retrieval/encoding.py", "text/chunking.py", "evaluation/runner.py",
             "evaluation/metrics.py", "evaluation/benchmark.py")
    return hashlib.sha256("\n".join(name + "\n" + (source / name).read_text(encoding="utf-8")
                                    for name in names).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_run(path):
    runs = {}
    with (Path(path) / "trace.jsonl").open(encoding="utf-8") as file:
        for line in file:
            runs[json.loads(line)["query_id"]] = []
    with (Path(path) / "run.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            runs.setdefault(row["query_id"], []).append(row["doc_id"])
    return runs


def worker(root, output, mode, query_mode, threads):
    manifest = read_json(root / "corpus/manifest.json")
    config = dict(source=mode, query_mode=query_mode, depth=100, rrf_constant=60, max_df=0.03,
                  device="cpu", dense_threads=threads, bm25_threads=1, cache=False,
                  latency_scope="raw query to final top-100, including rewriting, encoding and fusion",
                  warmup_queries=1, python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                  processor=platform.processor(), cpu_count=os.cpu_count())
    config["code_sha256"] = code_hash()
    config["packages"] = {name: importlib.metadata.version(name) for name in PACKAGES}
    files = []
    with ExitStack() as stack:
        bm25 = dense = None
        if mode in {"bm25", "hybrid"}:
            from tot_search.retrieval.bm25 import BM25
            bm25 = BM25(root, max_df=0.03)
            stack.callback(bm25.close)
            files.append(root / "database/bm25.sqlite")
        if mode in {"dense", "hybrid"}:
            import faiss
            import torch
            from huggingface_hub.constants import HF_HUB_CACHE
            from tot_search.retrieval.dense import DenseRetriever
            from tot_search.text.chunking import MODEL_NAME

            torch.set_num_threads(threads)
            torch.set_num_interop_threads(1)
            faiss.omp_set_num_threads(threads)

            class RecordingDense(DenseRetriever):
                def __init__(self):
                    super().__init__(root, n_threads=threads, device="cpu")
                    self.recorded = {}

                def encode_queries(self, texts, batch_size=64):
                    texts = list(texts)
                    vectors = super().encode_queries(texts, batch_size)
                    for text, vector in zip(texts, vectors):
                        self.recorded[text] = vector.copy()
                    return vectors

            dense = RecordingDense()
            config["encoder"] = MODEL_NAME
            config["dense_candidate_k"] = dense.candidate_k
            revision = Path(HF_HUB_CACHE) / ("models--" + MODEL_NAME.replace("/", "--")) / "refs/main"
            if revision.exists():
                config["encoder_revision"] = revision.read_text().strip()
            files.extend(root / "vector_storage/lead" / name for name in ("flat.faiss", "rows.parquet"))
        config["index_disk_mb"] = sum(disk_mb(path) for path in files)
        config["shared_corpus_disk_mb"] = disk_mb(root / "corpus")
        pipeline = Pipeline(bm25.retrieve if bm25 else None, dense.retrieve if dense else None,
                            mode=mode, query_mode=query_mode)
        stats = run(root, pipeline.retrieve, output, split="dev3", config=config)
        if dense:
            import numpy as np
            texts = sorted(dense.recorded)
            np.save(output / "query_vectors.npy", np.stack([dense.recorded[text] for text in texts]))
            (output / "query_vectors.json").write_text(json.dumps(texts) + "\n", encoding="utf-8")
    variants = []
    with (output / "trace.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            variants.append(dict(query_id=row["query_id"], variants=row["variants"]))
    (output / "variants.jsonl").write_text("".join(json.dumps(row) + "\n" for row in variants), encoding="utf-8")
    pool = dict(version=manifest["version"], id_sha256=manifest["id_sha256"], split="dev3", k=100,
                config=config, runs=read_run(output))
    (output / "pool.json").write_text(json.dumps(pool, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(mode=mode, query_mode=query_mode, queries=stats["queries"],
                          mrr10=stats["MRR@10"], success100=stats["Success@100"],
                          p95_ms=stats["query_p95_ms"], peak_ram_mb=stats["peak_ram_query_mb"])), flush=True)


def launch(root, output, mode, query_mode, threads):
    if (output / "metrics.json").exists():
        stats = read_json(output / "metrics.json")
        manifest = read_json(root / "corpus/manifest.json")
        config = stats["config"]
        artifacts = ["run.jsonl", "trace.jsonl", "variants.jsonl", "pool.json"]
        if mode != "bm25":
            artifacts.extend(("query_vectors.npy", "query_vectors.json"))
        if any(not (output / name).exists() for name in artifacts):
            raise FileNotFoundError(f"Completed run is missing exported artifacts: {output}")
        if (stats["id_sha256"] != manifest["id_sha256"] or stats["split"] != "dev3"
                or config["source"] != mode or config["query_mode"] != query_mode
                or config["dense_threads"] != threads or config["cache"]
                or config["depth"] != 100 or config["rrf_constant"] != 60 or config["max_df"] != 0.03
                or config["packages"] != {name: importlib.metadata.version(name) for name in PACKAGES}
                or config.get("code_sha256") != code_hash()):
            raise ValueError(f"Existing run has an incompatible configuration: {output}")
        print(f"Using saved run: {relative_path(output)}", flush=True)
        return
    if output.exists():
        raise FileExistsError(f"Incomplete run exists; preserve it and use a new output path: {output}")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), PYTHONIOENCODING="utf-8")
    command = [sys.executable, str(Path(__file__).resolve()), "--root", str(root), "--output", str(output),
               "--worker", "--mode", mode, "--query-mode", query_mode, "--threads", str(threads)]
    print(f"Running {mode}/{query_mode}: {relative_path(output)}", flush=True)
    subprocess.run(command, check=True, env=env)


def summarize(root, output, experiment, runs):
    queries, gold = load_split(root, "dev3")
    metrics = {name: read_json(path / "metrics.json") for name, path in runs.items()}
    ranked = {name: read_run(path) for name, path in runs.items()}
    baseline = next(iter(metrics.values()))
    summary = dict(experiment=experiment, version=baseline["version"],
                   id_sha256=baseline["id_sha256"], split="dev3",
                   metrics=metrics, run_paths={name: relative_path(path) for name, path in runs.items()})
    if experiment == "e1":
        found = {name: {(qid, doc_id) for qid, ids in result.items() for doc_id in ids if doc_id in gold[qid]}
                 for name, result in ranked.items()}
        left, right = found["bm25"], found["dense"]
        assert found["hybrid"] <= left | right
        summary["gold_pairs"] = dict(bm25_only=len(left - right), dense_only=len(right - left),
                                     both=len(left & right), union=len(left | right),
                                     rrf_retained=len(found["hybrid"]),
                                     rrf_dropped=len((left | right) - found["hybrid"]))
        groups = dict(bm25_only=0, dense_only=0, both=0, neither=0)
        for qid in gold:
            a = bool(set(ranked["bm25"].get(qid, [])) & gold[qid])
            b = bool(set(ranked["dense"].get(qid, [])) & gold[qid])
            if a and b:
                group = "both"
            elif a:
                group = "bm25_only"
            elif b:
                group = "dense_only"
            else:
                group = "neither"
            groups[group] += 1
        summary["query_coverage"] = groups
    else:
        rows = []
        for query in queries:
            ranks = {name: next((rank for rank, doc_id in enumerate(result.get(query.query_id, []), 1)
                                 if doc_id in gold[query.query_id]), None) for name, result in ranked.items()}
            rows.append(dict(query_id=query.query_id, text=query.text, ranks=ranks))
        changes = []
        for row in rows:
            before, after = row["ranks"]["raw"] or 101, row["ranks"]["multi"] or 101
            if before != after:
                changes.append(dict(**row, change="improvement" if after < before else "regression"))
        summary["rank_changes"] = changes
        summary["selected_query_mode"] = max(metrics, key=lambda name:
            (metrics[name]["MRR@10"], metrics[name]["Success@100"], -metrics[name]["query_p95_ms"]))
        summary["selection_rule"] = "dev3 MRR@10, then Success@100, then lower end-to-end p95"
        summary["budget_control"] = "raw depth = 100 times the number of distinct raw/clean/relaxed texts after whitespace normalization"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{experiment}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=["e1", "e3", "all"], default="all")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--query-mode", choices=["raw", "clean", "multi", "raw_deep"], default="raw")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.worker:
        worker(root, output, args.mode, args.query_mode, args.threads)
        return
    output.mkdir(parents=True, exist_ok=True)
    if args.experiment in {"e1", "all"}:
        runs = {name: output / "e1" / name for name in ("bm25", "dense", "hybrid")}
        for name, path in runs.items():
            launch(root, path, name, "raw", args.threads)
        summarize(root, output, "e1", runs)
    if args.experiment in {"e3", "all"}:
        e1 = output / "e1/hybrid"
        raw = e1 if (e1 / "metrics.json").exists() else output / "e3/raw"
        runs = dict(raw=raw, **{name: output / "e3" / name for name in ("clean", "multi", "raw_deep")})
        for name, path in runs.items():
            launch(root, path, "hybrid", name, args.threads)
        summarize(root, output, "e3", runs)


if __name__ == "__main__":
    main()
