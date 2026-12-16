import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer

from tot_search.data.corpus import iter_docs
from tot_search.data.sampling import id_hash
from tot_search.evaluation.benchmark import disk_mb, peak_mb
from tot_search.text.chunking import MODEL_NAME, build_lead_chunks, get_tokenizer

def pick_device(device=None):
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def load_model(model_name=MODEL_NAME, device=None, revision=None):
    dev = pick_device(device)
    try:
        model = SentenceTransformer(model_name, device=dev, revision=revision, local_files_only=True)
    except OSError:
        model = SentenceTransformer(model_name, device=dev, revision=revision)
    model.max_seq_length = 256
    return model

def encode_texts(model, texts, batch_size=128):
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(vecs, dtype=np.float32)

def encode_chunks(chunks, out_dir, model_name=MODEL_NAME, batch_size=128, shard_size=50_000, device=None,
                  *, revision=None, progress=False):
    start = perf_counter()
    out_dir = Path(out_dir)
    vec_dir = out_dir / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)
    for old in vec_dir.glob("part_*.npy"):
        old.unlink()

    model = load_model(model_name, device, revision)
    dev = str(model.device)

    rows = []
    shard_idx = 0
    for offset in range(0, len(chunks), shard_size):
        part = chunks[offset : offset + shard_size]
        vecs = encode_texts(model, [c.text for c in part], batch_size=batch_size)
        np.save(vec_dir / f"part_{shard_idx:04d}.npy", vecs)
        for i, chunk in enumerate(part):
            rows.append((offset + i, chunk.chunk_id, chunk.doc_id))
        shard_idx += 1
        if progress:
            print(f"MiniLM: {offset + len(part)}/{len(chunks)}", flush=True, file=sys.stderr)

    table = pa.Table.from_pydict(
        {
            "row_id": [r[0] for r in rows],
            "chunk_id": [r[1] for r in rows],
            "doc_id": [r[2] for r in rows],
        },
        schema=pa.schema([("row_id", pa.int64()), ("chunk_id", pa.string()), ("doc_id", pa.string())]),
    )
    pq.write_table(table, out_dir / "rows.parquet")

    elapsed = perf_counter() - start
    return {
        "encode_time_s": elapsed,
        "docs_per_s": len(chunks) / elapsed if elapsed > 0 else 0.0,
        "peak_ram_encode_mb": peak_mb(),
        "vectors_disk_mb": disk_mb(vec_dir),
        "rows": len(rows),
        "shards": shard_idx,
        "device": dev,
        "model": model_name,
    }

def build_lead_vectors(root, storage_name="lead", model_name=MODEL_NAME, batch_size=128, shard_size=50_000, device=None,
                       *, revision=None, progress=False):
    root = Path(root)
    manifest = json.loads((root / "corpus/manifest.json").read_text())
    out_dir = root / "vector_storage" / storage_name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    tokenizer = get_tokenizer(model_name, revision)
    chunks, chunk_stats = build_lead_chunks(iter_docs(root), tokenizer=tokenizer, max_tokens=256)
    chunk_time = perf_counter() - t0

    if id_hash(c.doc_id for c in chunks) != manifest["id_sha256"]:
        raise ValueError("Chunk IDs differ from manifest")

    enc_stats = encode_chunks(chunks, out_dir, model_name=model_name, batch_size=batch_size,
                              shard_size=shard_size, device=device, revision=revision, progress=progress)
    stats = {
        "id_sha256": manifest["id_sha256"],
        "chunk_time_s": chunk_time,
        **chunk_stats,
        **enc_stats,
    }
    (out_dir / "encode_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
