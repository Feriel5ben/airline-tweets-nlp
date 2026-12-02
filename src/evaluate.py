"""Metrics, plots and result logging shared by every model."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

RESULTS_FILE = Path(__file__).resolve().parents[1] / "results" / "classification_results.csv"


def evaluate(y_true, y_pred) -> dict[str, float]:
    """Headline metrics. Macro-F1 is the main one because classes are imbalanced."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return pd.DataFrame(report).T.drop(index=["accuracy", "macro avg", "weighted avg"])


def plot_confusion_matrix(y_true, y_pred, labels, title: str = "") -> None:
    """Row-normalised: each row shows where the complaints of one true class end up."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    plt.show()


def most_confused(y_true, y_pred, labels, top: int = 5) -> pd.DataFrame:
    """The `top` (true, predicted) pairs with the most errors."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    np.fill_diagonal(matrix, 0)
    pairs = [(labels[i], labels[j], matrix[i, j]) for i, j in zip(*np.nonzero(matrix))]
    pairs.sort(key=lambda pair: pair[2], reverse=True)
    return pd.DataFrame(pairs[:top], columns=["true", "predicted", "n_errors"])


def log_result(model: str, split: str, metrics: dict, params: dict | None = None,
               path: Path = RESULTS_FILE) -> None:
    """Append one row to the shared results table (re-running replaces the old row)."""
    plain_params = {k: v.item() if hasattr(v, "item") else v for k, v in (params or {}).items()}
    row = {"model": model, "split": split, **metrics, "params": str(plain_params)}
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not table.empty:
        table = table[~((table["model"] == model) & (table["split"] == split))]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([table, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
