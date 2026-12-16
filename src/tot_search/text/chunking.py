import re
from bisect import bisect_right

from transformers import AutoTokenizer

from tot_search.contracts import Chunk

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def get_tokenizer(model_name=MODEL_NAME, revision=None):
    try:
        return AutoTokenizer.from_pretrained(model_name, revision=revision, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(model_name, revision=revision)

def build_lead_chunks(docs, tokenizer=None, max_tokens=256):
    tokenizer = tokenizer or get_tokenizer()
    limit = max_tokens - tokenizer.num_special_tokens_to_add(pair=False)
    chunks = []
    truncated = 0
    for doc in docs:
        raw = f"{doc.title}\n{doc.text}".strip() if doc.title else doc.text.strip()
        head = raw[:3000]
        ids = tokenizer.encode(head, add_special_tokens=False)
        if len(ids) > limit or len(raw) > len(head):
            truncated += 1
            ids = ids[:limit]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        n_tokens = len(ids) + tokenizer.num_special_tokens_to_add(pair=False)
        chunks.append(Chunk(f"{doc.doc_id}:0", doc.doc_id, text, n_tokens))
    stats = {
        "total_docs": len(chunks),
        "truncated_docs": truncated,
        "truncated_ratio": truncated / len(chunks) if chunks else 0.0,
    }
    return chunks, stats


def _boundaries(text, offsets, pattern):
    ends = [end for _, end in offsets]
    return sorted({bisect_right(ends, match.end()) for match in re.finditer(pattern, text)})


def _build_chunks(docs, mode, tokenizer, max_tokens, overlap, max_doc_tokens):
    tokenizer = tokenizer or get_tokenizer()
    special = tokenizer.num_special_tokens_to_add(pair=False)
    limit = max_tokens - special
    if overlap < 0 or limit <= overlap + 1 or max_doc_tokens < 1:
        raise ValueError("Invalid token limit or overlap")
    chunks, total, truncated = [], 0, 0
    for doc in docs:
        total += 1
        title = tokenizer.encode(doc.title, add_special_tokens=False)[:min(64, limit - overlap - 1)]
        encoded = tokenizer(doc.text, add_special_tokens=False, return_offsets_mapping=True,
                            truncation=False, verbose=False)
        tokens = encoded["input_ids"][:max_doc_tokens]
        offsets = encoded["offset_mapping"][:max_doc_tokens]
        truncated += len(encoded["input_ids"]) > max_doc_tokens
        capacity = limit - len(title)
        boundaries = []
        if mode == "recursive":
            boundaries = [_boundaries(doc.text, offsets, r"\n\s*\n"),
                          _boundaries(doc.text, offsets, r"[.!?](?:[\"')\]]*)(?=\s|$)")]
        start, number = 0, 0
        while start < len(tokens) or number == 0:
            end = min(start + capacity, len(tokens))
            if end < len(tokens):
                for points in boundaries:
                    i = bisect_right(points, end) - 1
                    if i >= 0 and points[i] > start + max(overlap, capacity // 2):
                        end = points[i]
                        break
            while True:
                body = doc.text[offsets[start][0]:offsets[end - 1][1]] if end > start else ""
                text = (tokenizer.decode(title, skip_special_tokens=True) + "\n" + body).strip()
                n_tokens = len(tokenizer.encode(text, add_special_tokens=True))
                if n_tokens <= max_tokens:
                    break
                end -= 1
                if end <= start:
                    raise ValueError(f"Cannot fit a token from {doc.doc_id}")
            chunks.append(Chunk(f"{doc.doc_id}:{number}", doc.doc_id, text, n_tokens))
            number += 1
            if end >= len(tokens):
                break
            start = max(start + 1, end - overlap)
    return chunks, dict(total_docs=total, total_chunks=len(chunks), truncated_docs=truncated,
                        truncated_ratio=truncated / total if total else 0.0,
                        max_tokens=max_tokens, overlap=overlap, max_doc_tokens=max_doc_tokens)


def build_fixed_chunks(docs, tokenizer=None, max_tokens=256, overlap=32, max_doc_tokens=2048):
    return _build_chunks(docs, "fixed", tokenizer, max_tokens, overlap, max_doc_tokens)


def build_recursive_chunks(docs, tokenizer=None, max_tokens=256, overlap=32, max_doc_tokens=2048):
    return _build_chunks(docs, "recursive", tokenizer, max_tokens, overlap, max_doc_tokens)
