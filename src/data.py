"""Loading, cleaning and splitting of the Twitter US Airline Sentiment data (Tweets.csv).

Every notebook goes through this module so that all models are trained and
evaluated on exactly the same train / validation / test files.
"""
import html
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SEED = 42

TEXT_COL = "text"
KEEP_COLS = ["tweet_id", "airline", "airline_sentiment", "airline_sentiment_confidence",
             "negativereason", TEXT_COL]

# Our task: for a tweet sent to an airline, decide which team should look at it.
# Negative tweets get their "reason" (assigned by crowd workers in the dataset),
# positive and neutral tweets need no action. Close reasons are merged
# (lost + damaged luggage). Check this map against the table of notebook 01.
NO_COMPLAINT = "no_complaint"
REASON_MAP = {
    "customer service issue": "customer_service",
    "late flight": "late_flight",
    "can't tell": "unclear",
    "cancelled flight": "cancelled_flight",
    "lost luggage": "luggage",
    "damaged luggage": "luggage",
    "bad flight": "bad_flight",
    "flight booking problems": "booking_problems",
    "flight attendant complaints": "flight_attendant",
    "longlines": "long_lines",
}


def normalise_column(name: str) -> str:
    """'Airline Sentiment' -> 'airline_sentiment'."""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def find_raw_csv(raw_dir: Path = RAW_DIR) -> Path:
    """Return the largest CSV in `raw_dir` (Tweets.csv; `database.sqlite` is ignored)."""
    csv_files = sorted(raw_dir.rglob("*.csv"), key=lambda p: p.stat().st_size)
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in {raw_dir}. Put Tweets.csv in data/raw/ (see the README).")
    return csv_files[-1]


def load_raw(path: Path | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Read only the columns we need, with normalised column names."""
    path = path or find_raw_csv()
    df = pd.read_csv(
        path,
        usecols=lambda col: normalise_column(col) in KEEP_COLS,
        dtype=str,
        nrows=nrows,
    )
    df.columns = [normalise_column(c) for c in df.columns]
    return df


def clean_text(text: str) -> str:
    """Remove what carries no meaning for the task and normalise whitespace.

    - links (https://t.co/...) -> removed,
    - @mentions (the airline account, other users) -> removed: the airline is kept in its own column,
    - '#' sign removed but the word is kept (#delayed -> delayed),
    - HTML entities (&amp;) decoded.
    """
    text = html.unescape(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", " ")
    return re.sub(r"\s+", " ", text).strip()


def make_label(sentiment: pd.Series, reason: pd.Series) -> pd.Series:
    """negative tweet -> its (merged) reason; positive or neutral -> 'no_complaint'.

    A negative tweet whose reason is missing or not in REASON_MAP gets NaN and is dropped later.
    """
    sentiment = sentiment.str.lower().str.strip()
    label = reason.str.lower().str.strip().map(REASON_MAP).where(sentiment == "negative")
    return label.mask(sentiment.isin(["positive", "neutral"]), NO_COMPLAINT)


def prepare(
    df: pd.DataFrame,
    min_words: int = 3,
    min_class_count: int = 150,
    n_total: int | None = None,
    seed: int = SEED,
    verbose: bool = True,
) -> pd.DataFrame:
    """Raw dataframe -> clean dataframe with `airline`, `label` and `text` columns."""

    def report(step: str, frame: pd.DataFrame) -> None:
        if verbose:
            print(f"{step:<45} {len(frame):>8,} rows")

    report("raw", df)
    df = df.dropna(subset=[TEXT_COL]).copy()
    df["label"] = make_label(df["airline_sentiment"], df["negativereason"])
    df = df.dropna(subset=["label"])
    report("with a usable label", df)

    df["text"] = df[TEXT_COL].map(clean_text)
    df = df[df["text"].str.split().str.len() >= min_words]
    report(f"with >= {min_words} words after cleaning", df)

    df = df.drop_duplicates(subset="text")  # retweets and duplicates would leak across splits
    report("after dropping duplicate texts", df)

    class_counts = df["label"].value_counts()
    df = df[df["label"].isin(class_counts[class_counts >= min_class_count].index)]
    report(f"in classes with >= {min_class_count} rows", df)

    if n_total and len(df) > n_total:
        df, _ = train_test_split(df, train_size=n_total, stratify=df["label"], random_state=seed)
        report("after stratified subsampling", df)

    return df[["airline", "label", "text"]].reset_index(drop=True)


def split(
    df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15, seed: int = SEED
) -> dict[str, pd.DataFrame]:
    """Stratified train / validation / test split."""
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    train, val = train_test_split(
        train_val,
        test_size=val_size / (1 - test_size),
        stratify=train_val["label"],
        random_state=seed,
    )
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def save_splits(splits: dict[str, pd.DataFrame], out_dir: Path = PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)


def load_splits(in_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(in_dir / f"{name}.parquet") for name in ("train", "val", "test")}
