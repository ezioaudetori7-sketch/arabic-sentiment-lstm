"""Evaluate a trained model on the held-out test split.

    python -m src.evaluate
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tensorflow.keras.preprocessing.sequence import pad_sequences

from .data import LABELS, load_dataset, split_dataset
from .tokenization import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--out", default="reports/metrics_lstm.json")
    p.add_argument("--name", default="Bidirectional LSTM")
    return p.parse_args()


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def plot_confusion(matrix, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(matrix, cmap="Blues")
    labels = [LABELS[0], LABELS[1]]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title, fontsize=10)
    total = sum(sum(row) for row in matrix)
    for i in range(2):
        for j in range(2):
            value = matrix[i][j]
            ax.text(
                j,
                i,
                f"{value:,}\n{value / total * 100:.1f}%",
                ha="center",
                va="center",
                color="white" if value > total / 4 else "black",
                fontsize=9,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    REPORTS.mkdir(exist_ok=True)
    artifacts = resolve(args.artifacts)
    config = json.loads((artifacts / "config.json").read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(artifacts / "tokenizer.json")
    model = tf.keras.models.load_model(artifacts / "model.keras")

    splits = split_dataset(load_dataset(), seed=config["seed"])
    test_df = splits["test"]

    x = pad_sequences(
        tokenizer.texts_to_sequences(list(test_df["text"])),
        maxlen=config["max_len"],
        padding="post",
        truncating="post",
    )
    proba = model.predict(x, batch_size=256, verbose=0).ravel()
    y_pred = (proba >= 0.5).astype(int)
    y_true = test_df["label"].to_numpy()

    report = classification_report(
        y_true, y_pred, target_names=[LABELS[0], LABELS[1]], output_dict=True, digits=4
    )
    result = {
        "model": args.name,
        "split": "test",
        "rows": int(len(test_df)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": {
            LABELS[0]: {k: round(float(v), 4) for k, v in report[LABELS[0]].items()},
            LABELS[1]: {k: round(float(v), 4) for k, v in report[LABELS[1]].items()},
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "best_val_accuracy": config["best_val_accuracy"],
        "epochs_run": config["epochs_run"],
    }

    print(f"\n== {args.name} on {result['rows']:,} held-out reviews")
    print(f"accuracy {result['accuracy']:.4f} | macro F1 {result['macro_f1']:.4f}")
    print(classification_report(y_true, y_pred, target_names=[LABELS[0], LABELS[1]], digits=4))

    out_path = resolve(args.out)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_confusion(
        result["confusion_matrix"],
        f"{args.name}, test split ({result['rows']:,} reviews)\naccuracy {result['accuracy']:.3f}",
        out_path.with_name("confusion_matrix.png"),
    )
    print(f"wrote {out_path} and confusion_matrix.png")


if __name__ == "__main__":
    main()
