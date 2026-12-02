"""Three search engines over a corpus of tweets, and ranking metrics.

All engines expose `scores_batch(queries) -> array (n_queries, n_documents)`.
Higher score = more relevant. `top_k` turns a score vector into ranked indices.
"""
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src import data

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CORPUS_SIZE = 20_000   # maximum number of tweets in the searchable collection
HYBRID_ALPHA = 0.5     # weight of TF-IDF in the hybrid engine (0.5 = plain average)


def load_corpus(n_documents: int = CORPUS_SIZE, seed: int = data.SEED):
    """The searchable collection: the complaints (not the praise) of the training set."""
    train = data.load_splits()["train"]
    train = train[train["label"] != data.NO_COMPLAINT]
    return train.sample(min(n_documents, len(train)), random_state=seed).reset_index(drop=True)


def sentence_transformer_encoder(model_name: str = EMBEDDING_MODEL):
    """Return `encode(texts) -> L2-normalised embeddings` (dot product = cosine)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def encode(texts, batch_size: int = 64) -> np.ndarray:
        return model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
        )

    return encode


def minmax_rows(matrix: np.ndarray) -> np.ndarray:
    """Rescale each row to [0, 1] so scores from different engines can be mixed."""
    low = matrix.min(axis=1, keepdims=True)
    span = matrix.max(axis=1, keepdims=True) - low
    return (matrix - low) / np.where(span > 0, span, 1.0)


class TfidfEngine:
    """Lexical search: cosine similarity between TF-IDF vectors."""

    name = "tfidf"

    def __init__(self, **vectorizer_kwargs):
        options = {"sublinear_tf": True, "stop_words": "english", "min_df": 2, **vectorizer_kwargs}
        self.vectorizer = TfidfVectorizer(**options)

    def fit(self, documents):
        self.matrix = self.vectorizer.fit_transform(documents)  # rows are L2-normalised
        return self

    def scores_batch(self, queries) -> np.ndarray:
        return (self.vectorizer.transform(queries) @ self.matrix.T).toarray()


class EmbeddingEngine:
    """Semantic search: cosine similarity between sentence embeddings."""

    name = "embedding"

    def __init__(self, encoder):
        self.encoder = encoder

    def fit(self, documents, embeddings: np.ndarray | None = None):
        self.embeddings = embeddings if embeddings is not None else self.encoder(documents)
        return self

    def scores_batch(self, queries) -> np.ndarray:
        return np.asarray(self.encoder(queries)) @ self.embeddings.T


class HybridEngine:
    """alpha * TF-IDF + (1 - alpha) * embedding, after min-max scaling per query."""

    name = "hybrid"

    def __init__(self, tfidf: TfidfEngine, embedding: EmbeddingEngine, alpha: float = HYBRID_ALPHA):
        self.tfidf, self.embedding, self.alpha = tfidf, embedding, alpha

    def scores_batch(self, queries) -> np.ndarray:
        return combine(self.tfidf.scores_batch(queries), self.embedding.scores_batch(queries), self.alpha)


def combine(tfidf_scores: np.ndarray, embedding_scores: np.ndarray, alpha: float) -> np.ndarray:
    """Hybrid scores from precomputed score matrices (lets us scan alpha cheaply)."""
    return alpha * minmax_rows(tfidf_scores) + (1 - alpha) * minmax_rows(embedding_scores)


def top_k(scores: np.ndarray, k: int = 5) -> np.ndarray:
    """Indices of the k best scores, best first. Works on one row or a matrix."""
    k = min(k, scores.shape[-1])
    unsorted = np.argpartition(-scores, k - 1, axis=-1)[..., :k]
    order = np.argsort(-np.take_along_axis(scores, unsorted, axis=-1), axis=-1)
    return np.take_along_axis(unsorted, order, axis=-1)


def precision_at_k(ranked_relevance, k: int = 5) -> float:
    """Share of the first k results that are relevant (relevance 0 / 1, or graded > 0)."""
    top = np.asarray(ranked_relevance)[:k]
    return float((top > 0).mean())


def reciprocal_rank(ranked_relevance, k: int = 5) -> float:
    """1 / rank of the first relevant result (0 if none in the top k). Its mean over queries is the MRR."""
    for rank, relevance in enumerate(np.asarray(ranked_relevance)[:k], start=1):
        if relevance > 0:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranked_gains, k: int = 5, pool_gains=None) -> float:
    """nDCG@k. `pool_gains` = gains of every judged document for the query (defines the ideal)."""
    gains = np.asarray(ranked_gains, dtype=float)[:k]
    ideal = np.sort(np.asarray(pool_gains if pool_gains is not None else ranked_gains, dtype=float))[::-1][:k]
    discounts = 1 / np.log2(np.arange(2, len(gains) + 2))
    ideal_discounts = 1 / np.log2(np.arange(2, len(ideal) + 2))
    best = (ideal * ideal_discounts).sum()
    return float((gains * discounts).sum() / best) if best > 0 else 0.0


def embeddings_cache_path(n_documents: int) -> Path:
    return data.PROCESSED_DIR / f"corpus_embeddings_{n_documents}.npy"
