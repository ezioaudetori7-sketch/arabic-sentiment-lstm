"""Train the sentiment classifier and save the artefacts predict/evaluate need.

    python -m src.train
    python -m src.train --epochs 12 --max-len 120
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from .data import LABELS, load_dataset, split_dataset
from .model import build_model
from .tokenization import save_tokenizer

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-len", type=int, default=80, help="tokens per review")
    p.add_argument("--vocab-size", type=int, default=30000)
    p.add_argument("--embedding-dim", type=int, default=64)
    p.add_argument("--lstm-units", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--artifacts", default="artifacts", help="where to write the model")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    artifacts = Path(args.artifacts)
    if not artifacts.is_absolute():
        artifacts = ROOT / artifacts
    artifacts.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    df = load_dataset()
    splits = split_dataset(df, seed=args.seed)
    train_df, val_df = splits["train"], splits["val"]
    print(f"corpus: {len(df):,} unique reviews | train {len(train_df):,} | val {len(val_df):,}")
    print("label balance:", df["label"].value_counts(normalize=True).round(3).to_dict())

    tokenizer = Tokenizer(num_words=args.vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_df["text"])
    vocab_size = min(args.vocab_size, len(tokenizer.word_index) + 1)

    def encode(texts):
        seqs = tokenizer.texts_to_sequences(texts)
        return pad_sequences(seqs, maxlen=args.max_len, padding="post", truncating="post")

    train_x, val_x = encode(train_df["text"]), encode(val_df["text"])
    print(f"vocabulary: {vocab_size:,} tokens | train {train_x.shape} | val {val_x.shape}")

    model = build_model(
        vocab_size=vocab_size,
        max_len=args.max_len,
        embedding_dim=args.embedding_dim,
        lstm_units=args.lstm_units,
        dropout=args.dropout,
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            artifacts / "model.keras", monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=args.patience, restore_best_weights=True
        ),
    ]

    history = model.fit(
        train_x,
        train_df["label"].to_numpy(),
        validation_data=(val_x, val_df["label"].to_numpy()),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    config = {
        "max_len": args.max_len,
        "vocab_size": vocab_size,
        "labels": {str(k): v for k, v in LABELS.items()},
        "architecture": "Embedding(64) -> Bidirectional(LSTM 64) -> Dropout 0.4 -> Dense 32 -> sigmoid",
        "corpus_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "epochs_run": len(history.history["loss"]),
        "best_val_accuracy": round(float(max(history.history["val_accuracy"])), 4),
        "seed": args.seed,
    }
    save_tokenizer(tokenizer, artifacts / "tokenizer.json")
    (artifacts / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (REPORTS / "history.json").write_text(
        json.dumps({k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=2),
        encoding="utf-8",
    )

    print(f"\nbest validation accuracy: {config['best_val_accuracy']:.4f}")
    print(f"artefacts written to {artifacts}")


if __name__ == "__main__":
    main()
