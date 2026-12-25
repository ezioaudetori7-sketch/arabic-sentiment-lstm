"""Classic baseline: TF-IDF word n-grams + logistic regression.

A floor to measure the LSTM against. It takes seconds to fit, so any gain from
the LSTM has to be worth its training time.

    python -m src.baseline
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .data import LABELS, load_dataset, split_dataset

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    splits = split_dataset(load_dataset())
    train_df, test_df = splits["train"], splits["test"]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True
    )
    x_train = vectorizer.fit_transform(train_df["text"])
    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(x_train, train_df["label"])
    print(f"features: {x_train.shape[1]:,} | training rows: {x_train.shape[0]:,}")

    y_pred = model.predict(vectorizer.transform(test_df["text"]))
    y_true = test_df["label"].to_numpy()
    report = classification_report(
        y_true, y_pred, target_names=[LABELS[0], LABELS[1]], output_dict=True, digits=4
    )
    result = {
        "model": "tfidf_logreg",
        "split": "test",
        "rows": int(len(test_df)),
        "features": int(x_train.shape[1]),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": {
            LABELS[0]: {k: round(float(v), 4) for k, v in report[LABELS[0]].items()},
            LABELS[1]: {k: round(float(v), 4) for k, v in report[LABELS[1]].items()},
        },
    }
    print(f"accuracy {result['accuracy']:.4f} | macro F1 {result['macro_f1']:.4f}")

    names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_.ravel()
    result["top_positive_terms"] = names[np.argsort(coefs)[-12:][::-1]].tolist()
    result["top_negative_terms"] = names[np.argsort(coefs)[:12]].tolist()

    (REPORTS / "metrics_baseline.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("wrote reports/metrics_baseline.json")


if __name__ == "__main__":
    main()
