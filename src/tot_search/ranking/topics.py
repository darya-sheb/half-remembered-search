from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def topic_text(doc, intro_chars=3000):
    return f"{doc.title}\n{doc.text[:intro_chars]}".strip()


class TopicModel:
    def __init__(self, n_topics=32, max_features=50000, seed=42, intro_chars=3000):
        self.n_topics = n_topics
        self.intro_chars = intro_chars
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english",
                                         sublinear_tf=True, dtype=np.float64)
        self.nmf = NMF(n_components=n_topics, init="nndsvda", random_state=seed, max_iter=400)

    def fit(self, texts):
        matrix = self.vectorizer.fit_transform(texts)
        if min(matrix.shape) < self.n_topics:
            raise ValueError("Training sample or vocabulary is smaller than n_topics")
        self.nmf.fit(matrix)
        return self

    def transform(self, texts):
        texts = list(texts)
        if not texts:
            return np.empty((0, self.n_topics), dtype=np.float32)
        matrix = self.vectorizer.transform(texts)
        return normalize(self.nmf.transform(matrix)).astype(np.float32)

    def transform_docs(self, docs):
        return self.transform(topic_text(doc, self.intro_chars) for doc in docs)

    def rerank(self, query, hits, docs, weight=0.1):
        docs = list(docs)
        vectors = dict(zip((doc.doc_id for doc in docs), self.transform_docs(docs)))
        return rerank(hits, self.transform([query])[0], vectors, weight)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        return joblib.load(path)


def rerank(hits, query_vector, doc_vectors, weight=0.1):
    hits = list(hits)
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Expected a finite nonnegative topic weight")
    if len({h.doc_id for h in hits}) != len(hits):
        raise ValueError("Duplicate candidate document")
    if any(h.rank != rank for rank, h in enumerate(hits, 1)):
        raise ValueError("Candidate ranks must be consecutive and start at one")
    query = np.asarray(query_vector).reshape(-1)
    if not hits or weight == 0 or np.linalg.norm(query) == 0:
        return hits
    vectors = np.stack([doc_vectors[h.doc_id] for h in hits])
    if vectors.shape[1] != len(query) or not np.isfinite(vectors).all() or not np.isfinite(query).all():
        raise ValueError("Invalid topic vectors")
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    scores = np.divide(vectors @ query, norms, out=np.zeros(len(hits)), where=norms > 0)
    topic_order = sorted(range(len(hits)), key=lambda i: (-scores[i], hits[i].doc_id))
    topic_ranks = {i: rank for rank, i in enumerate(topic_order, 1)}
    ranked = sorted(enumerate(hits), key=lambda row:
                    (row[1].rank + weight * topic_ranks[row[0]], row[1].doc_id))
    return [replace(hit, rank=rank, score=-(hit.rank + weight * topic_ranks[i]), source="topics")
            for rank, (i, hit) in enumerate(ranked, 1)]
