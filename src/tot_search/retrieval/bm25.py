import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter

from tot_search.contracts import Hit, Variant
from tot_search.data.corpus import iter_docs
from tot_search.data.sampling import id_hash
from tot_search.evaluation.benchmark import disk_mb, peak_mb


def index_docs(db, docs):
    db.execute("CREATE TABLE pages (doc_id TEXT UNIQUE, title TEXT, url TEXT)")
    db.execute("CREATE VIRTUAL TABLE docs USING fts5(title, text, tokenize='unicode61')")
    for rowid, doc in enumerate(docs, 1):
        db.execute("INSERT INTO pages(rowid, doc_id, title, url) VALUES (?, ?, ?, ?)",
                   (rowid, doc.doc_id, doc.title, doc.url))
        db.execute("INSERT INTO docs(rowid, title, text) VALUES (?, ?, ?)",
                   (rowid, doc.title, doc.text))
    db.execute("INSERT INTO docs(docs) VALUES ('optimize')")
    db.execute("CREATE VIRTUAL TABLE temp.vocab USING fts5vocab(main, docs, row)")
    db.execute("CREATE TABLE frequent AS SELECT term, doc FROM vocab WHERE doc >= 10")


def build(root):
    start = perf_counter()
    root = Path(root)
    manifest = json.loads((root / "corpus/manifest.json").read_text())
    path = root / "database/bm25.sqlite"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with closing(sqlite3.connect(tmp)) as db, db:
        index_docs(db, iter_docs(root))
        ids = (row[0] for row in db.execute("SELECT doc_id FROM pages"))
        if id_hash(ids) != manifest["id_sha256"]:
            raise ValueError("Index IDs differ from manifest")
        db.execute("CREATE TABLE metadata (id_sha256 TEXT)")
        db.execute("INSERT INTO metadata VALUES (?)", (manifest["id_sha256"],))
    tmp.replace(path)
    stats = dict(build_time_s=perf_counter() - start, peak_ram_build_mb=peak_mb(),
                 disk_mb=disk_mb(path), docs=manifest["docs"], id_sha256=manifest["id_sha256"],
                 sqlite=sqlite3.sqlite_version, tokenizer="unicode61", columns=["title", "text"])
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


class BM25:
    def __init__(self, root, max_df=1.0):
        if not 0 < max_df <= 1:
            raise ValueError("Expected 0 < max_df <= 1")
        root = Path(root)
        path = root / "database/bm25.sqlite"
        manifest = json.loads((root / "corpus/manifest.json").read_text())
        self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        if self.db.execute("SELECT id_sha256 FROM metadata").fetchone()[0] != manifest["id_sha256"]:
            self.close()
            raise ValueError("Index and corpus differ")
        limit = max_df * manifest["docs"]
        self.stop = {word for word, in self.db.execute("SELECT term FROM frequent WHERE doc > ?", (limit,))}

    def close(self):
        self.db.close()

    def page(self, doc_id):
        return self.db.execute("SELECT title, url FROM pages WHERE doc_id = ?", (doc_id,)).fetchone()

    def retrieve(self, variant: Variant, k=100) -> list[Hit]:
        words = dict.fromkeys(re.findall(r"[^\W_]+", variant.text.lower()))
        if not words or k <= 0:
            return []
        terms = [word for word in words if word not in self.stop] or words
        match = " OR ".join(f'"{word}"' for word in terms)
        rows = self.db.execute("""
            SELECT doc_id, bm25(docs) AS score
            FROM docs JOIN pages ON pages.rowid = docs.rowid
            WHERE docs MATCH ?
            ORDER BY score, doc_id LIMIT ?
        """, (match, k))
        return [Hit(doc_id, rank, -score, "bm25", variant.variant_id)
                for rank, (doc_id, score) in enumerate(rows, 1)]
