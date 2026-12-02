import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import search  # noqa: E402
from src.llm import parse_grade, parse_label  # noqa: E402

DOCS = [
    "the debt collector keeps calling my phone every day",
    "my mortgage escrow account was miscalculated by the servicer",
    "unauthorized charge appeared on my credit card statement",
    "the bank closed my checking account without notice",
]


def fake_encoder(texts):
    """Stands in for a sentence-transformer: any callable texts -> normalised vectors works."""
    vectors = HashingVectorizer(n_features=128, norm="l2", alternate_sign=False).transform(list(texts))
    return vectors.toarray()


def test_engines_rank_the_matching_document_first():
    tfidf = search.TfidfEngine(min_df=1).fit(DOCS)
    embedding = search.EmbeddingEngine(fake_encoder).fit(DOCS)
    query = ["mortgage escrow servicer"]
    for engine in (tfidf, embedding, search.HybridEngine(tfidf, embedding, alpha=0.5)):
        assert search.top_k(engine.scores_batch(query)[0], k=1)[0] == 1


def test_hybrid_extremes_match_single_engines():
    tfidf = search.TfidfEngine(min_df=1).fit(DOCS)
    embedding = search.EmbeddingEngine(fake_encoder).fit(DOCS)
    query = ["credit card charge"]
    only_tfidf = search.HybridEngine(tfidf, embedding, alpha=1.0).scores_batch(query)
    only_embedding = search.HybridEngine(tfidf, embedding, alpha=0.0).scores_batch(query)
    assert np.array_equal(search.top_k(only_tfidf[0], 4), search.top_k(tfidf.scores_batch(query)[0], 4))
    assert np.array_equal(search.top_k(only_embedding[0], 4), search.top_k(embedding.scores_batch(query)[0], 4))


def test_top_k_on_matrix_is_sorted():
    scores = np.array([[0.1, 0.9, 0.5], [0.7, 0.2, 0.8]])
    assert search.top_k(scores, 2).tolist() == [[1, 2], [2, 0]]


def test_ranking_metrics():
    assert search.precision_at_k([1, 0, 1, 0, 0], k=5) == 0.4
    assert search.reciprocal_rank([0, 0, 1, 1], k=5) == 1 / 3           # first relevant at rank 3
    assert search.reciprocal_rank([0, 0], k=5) == 0.0
    assert search.ndcg_at_k([2, 1, 0], k=3) == 1.0                       # already ideal
    assert search.ndcg_at_k([0, 1, 2], k=3) < 1.0                        # best result ranked last
    assert search.ndcg_at_k([0, 0], k=2, pool_gains=[0, 0]) == 0.0       # nothing relevant


def test_llm_output_parsing():
    labels = ["credit_card", "credit_reporting", "mortgage"]
    assert parse_label("Credit card.", labels) == "credit_card"
    assert parse_label("I think it is credit reporting, not mortgage", labels) == "credit_reporting"
    assert parse_label("no idea", labels) == "invalid"
    assert parse_grade("2 - highly relevant") == 2
    assert parse_grade("maybe") is None
    assert parse_grade("7") is None
