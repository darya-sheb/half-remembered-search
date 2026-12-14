import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub.constants import HF_HUB_CACHE

from tot_search.contracts import Chunk
from tot_search.data.corpus import iter_docs, load_split, write_rows
from tot_search.evaluation.benchmark import disk_mb, peak_mb, percentiles
from tot_search.evaluation.runner import run
from tot_search.retrieval.encoding import encode_chunks, encode_texts, load_model
from tot_search.retrieval.dense import DenseRetriever, build_flat_index
from tot_search.text.chunking import MODEL_NAME, build_fixed_chunks, build_lead_chunks, build_recursive_chunks


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def build(args):
    manifest = read_json(args.root / "corpus/manifest.json")
    storage = args.root / "vector_storage" / args.scheme
    revision = Path(HF_HUB_CACHE) / "models--sentence-transformers--all-MiniLM-L6-v2/refs/main"
    signature = dict(id_sha256=manifest["id_sha256"], model=MODEL_NAME, max_tokens=256,
                     overlap=args.overlap, max_doc_tokens=args.max_doc_tokens, scheme=args.scheme,
                     threads=args.threads,
                     encoder_revision=revision.read_text().strip() if revision.exists() else None,
                     packages={p: importlib.metadata.version(p) for p in
                               ("numpy", "pyarrow", "torch", "transformers", "sentence-transformers", "faiss-cpu")},
                     code_sha256=hashlib.sha256(Path(__file__).read_bytes() +
                         (Path(__file__).resolve().parents[1] / "src/tot_search/text/chunking.py").read_bytes()).hexdigest())
    cached = storage / "e2_build.json"
    if cached.exists():
        if read_json(cached)["signature"] != signature:
            raise ValueError(f"Different chunk configuration already exists in {storage}")
        return
    external = args.scheme == "lead" and (storage / "flat.faiss").exists()
    if storage.exists() and any(storage.iterdir()) and not external:
        raise FileExistsError(f"Incomplete artifacts in {storage}; use a fresh corpus copy")
    storage.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    builder = dict(lead=build_lead_chunks, fixed=build_fixed_chunks, recursive=build_recursive_chunks)[args.scheme]
    options = {} if args.scheme == "lead" else dict(overlap=args.overlap, max_doc_tokens=args.max_doc_tokens)
    chunks, chunk_stats = builder(iter_docs(args.root), **options)
    chunk_time = perf_counter() - start
    write_rows(storage / "chunks.parquet", chunks, Chunk)
    if external:
        rows = pq.read_table(storage / "rows.parquet")
        if rows["chunk_id"].to_pylist() != [c.chunk_id for c in chunks] or rows["doc_id"].to_pylist() != [c.doc_id for c in chunks]:
            raise ValueError("Lead rows differ from prepared chunks")
        model = load_model(device=args.device)
        check = encode_texts(model, [c.text for c in chunks[:32]])
        saved = np.load(storage / "vectors/part_0000.npy", mmap_mode="r")[:len(check)]
        similarity = np.sum(check * saved, axis=1)
        if not np.all(similarity > 0.999):
            raise ValueError("External lead vectors use different inputs or encoder weights")
        enc = dict(encode_time_s=None, vectors_disk_mb=disk_mb(storage / "vectors"), rows=len(chunks),
                   device="external", model=MODEL_NAME, verification_min_cosine=float(similarity.min()))
    else:
        enc = encode_chunks(chunks, storage, batch_size=args.batch_size, device=args.device)
    index_stats = build_flat_index(storage, id_sha256=manifest["id_sha256"])
    stats = dict(signature=signature, chunk_time_s=chunk_time, chunk_stats=chunk_stats,
                 encoding=enc, index=index_stats, peak_ram_build_mb=peak_mb(),
                 external_lead_vectors=external, n_vectors=len(chunks),
                 packages={p: importlib.metadata.version(p) for p in
                           ("numpy", "pyarrow", "torch", "transformers", "sentence-transformers", "faiss-cpu")})
    write_json(cached, stats)


def measure(args):
    import torch
    torch.set_num_threads(args.threads)
    dense = DenseRetriever(args.root, storage_name=args.scheme, n_threads=args.threads, device=args.device)
    target = args.output / args.scheme
    stats = run(args.root, dense.retrieve, target, split="dev3",
                config=dict(encoder=MODEL_NAME, scheme=args.scheme, index="FlatIP", k=100, candidate_k=500,
                            max_tokens=256, overlap=args.overlap, max_doc_tokens=args.max_doc_tokens,
                            device=str(dense.model.device), threads=args.threads, cache=False,
                            platform=platform.platform()))
    qvectors = np.load(args.output / "query_vectors.npy")
    dense.search_vector(qvectors[0])
    times, counts = [], []
    for vector in qvectors:
        start = perf_counter()
        ranked, raw_ids = dense.search_vector(vector)
        times.append((perf_counter() - start) * 1000)
        counts.append(dict(chunks=len(raw_ids), articles=len(ranked)))
    latency = percentiles(times)
    stats.update(index_query_p50_ms=latency["p50"], index_query_p95_ms=latency["p95"],
                 index_latency_scope="FlatIP and article deduplication, shared preencoded queries",
                 candidates=counts, build=read_json(args.root / "vector_storage" / args.scheme / "e2_build.json"))
    write_json(target / "metrics.json", stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-doc-tokens", type=int, default=2048)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--phase", choices=["queries", "build", "measure"])
    parser.add_argument("--scheme", choices=["lead", "recursive", "fixed"])
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("Expected positive threads and batch-size")
    if args.phase:
        import torch
        torch.set_num_threads(args.threads)
    if args.phase == "queries":
        queries, _ = load_split(args.root, "dev3")
        model = load_model(device=args.device)
        np.save(args.output / "query_vectors.npy", encode_texts(model, [q.text for q in queries]))
        write_json(args.output / "query_ids.json", [q.query_id for q in queries])
    elif args.phase == "build":
        build(args)
    elif args.phase == "measure":
        measure(args)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads),
                   MKL_NUM_THREADS=str(args.threads), TOKENIZERS_PARALLELISM="false")
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
        subprocess.run(command + ["--phase", "queries"], env=env, check=True)
        results = {}
        for scheme in ("lead", "recursive", "fixed"):
            for phase in ("build", "measure"):
                subprocess.run(command + ["--phase", phase, "--scheme", scheme], env=env, check=True)
            results[scheme] = read_json(args.output / scheme / "metrics.json")
            print(scheme, results[scheme]["MRR@10"], flush=True)
        write_json(args.output / "summary.json", results)


if __name__ == "__main__":
    main()
