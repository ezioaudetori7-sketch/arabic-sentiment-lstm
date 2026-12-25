"""Saving and loading the fitted tokenizer.

Keras' ``Tokenizer.to_json`` stores ``word_index`` as a JSON string, which is
awkward to read back. This project stores the vocabulary as plain JSON so the
saved artefacts are inspectable.
"""

from __future__ import annotations

import json
from pathlib import Path

from tensorflow.keras.preprocessing.text import Tokenizer


def save_tokenizer(tokenizer: Tokenizer, path: Path) -> None:
    payload = {"num_words": tokenizer.num_words, "word_index": tokenizer.word_index}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_tokenizer(path: Path) -> Tokenizer:
    payload = json.loads(path.read_text(encoding="utf-8"))
    tokenizer = Tokenizer(num_words=payload.get("num_words"), oov_token="<OOV>")
    tokenizer.word_index = payload["word_index"]
    return tokenizer
