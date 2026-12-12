from transformers import AutoTokenizer

from tot_search.contracts import Chunk

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def get_tokenizer(model_name=MODEL_NAME):
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(model_name)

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
