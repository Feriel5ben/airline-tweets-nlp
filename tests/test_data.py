import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data  # noqa: E402


def test_clean_text_removes_links_mentions_and_hash():
    cleaned = data.clean_text("@United my flight is #delayed &amp; no news https://t.co/abc123 @bob")
    assert "@" not in cleaned and "http" not in cleaned and "#" not in cleaned
    assert "delayed" in cleaned and "& no news" in cleaned
    assert "  " not in cleaned


def test_normalise_column():
    assert data.normalise_column("Airline Sentiment") == "airline_sentiment"
    assert data.normalise_column("negativereason") == "negativereason"


def test_make_label_merges_reasons_and_keeps_praise_as_no_complaint():
    sentiment = pd.Series(["negative", "negative", "negative", "positive", "neutral", "negative"])
    reason = pd.Series(["Lost Luggage", "Damaged Luggage", "Can't Tell", None, None, "Something new"])
    labels = data.make_label(sentiment, reason).tolist()
    assert labels[:5] == ["luggage", "luggage", "unclear", "no_complaint", "no_complaint"]
    assert pd.isna(labels[5])  # unknown reason -> dropped later


def test_split_is_disjoint_stratified_and_complete():
    df = pd.DataFrame({
        "label": ["a"] * 80 + ["b"] * 20,
        "text": [f"tweet {i}" for i in range(100)],
    })
    parts = data.split(df)
    texts = [set(part["text"]) for part in parts.values()]
    assert sum(len(t) for t in texts) == 100
    assert not (texts[0] & texts[1]) and not (texts[0] & texts[2]) and not (texts[1] & texts[2])
    assert abs(parts["test"]["label"].eq("b").mean() - 0.2) < 0.05
