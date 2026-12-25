"""Predict the sentiment of one or more Arabic reviews.

    python -m src.predict --text "الغرفة نظيفة والطاقم متعاون جدا"
    python -m src.predict --text "الخدمة سيئة والمكان غير نظيف" --json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

from .data import LABELS
from .text import normalize_arabic
from .tokenization import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


class SentimentModel:
    def __init__(self, artifacts: Path = ARTIFACTS):
        self.config = json.loads((artifacts / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = load_tokenizer(artifacts / "tokenizer.json")
        self.model = tf.keras.models.load_model(artifacts / "model.keras")

    def predict(self, text: str) -> dict:
        clean = normalize_arabic(text)
        seq = self.tokenizer.texts_to_sequences([clean])
        padded = pad_sequences(
            seq, maxlen=self.config["max_len"], padding="post", truncating="post"
        )
        probability = float(self.model.predict(padded, verbose=0).ravel()[0])
        return {
            "text": text,
            "normalized": clean,
            "label": LABELS[int(probability >= 0.5)],
            "confidence": round(max(probability, 1 - probability), 4),
            "probability_positive": round(probability, 4),
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", action="append", required=True, help="repeatable")
    p.add_argument("--json", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = SentimentModel()
    results = [model.predict(t) for t in args.text]
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return
    for r in results:
        print(f"{r['label']:>8}  {r['confidence']:.3f}  {r['text']}")


if __name__ == "__main__":
    main()
