"""Re-build data/hard_balanced.parquet from the published HARD archive.

    python -m scripts.download_data

Downloads the balanced half of the Hotel Arabic-Reviews Dataset from its
GitHub repository, keeps reviews rated 1, 2, 4 or 5 (3-star reviews are not in
the balanced set), maps 4-5 to positive and 1-2 to negative, and writes a
parquet file. The parquet file is already in the repository, so this script is
only needed to refresh or verify it.
"""

from __future__ import annotations

import csv
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "hard_balanced.parquet"
URL = (
    "https://github.com/elnagara/HARD-Arabic-Dataset/raw/master/data/balanced-reviews.zip"
)


def main() -> None:
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    name = archive.namelist()[0]
    raw = archive.read(name)
    text = raw.decode("utf-16")
    rows = list(csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))
    header, rows = rows[0], rows[1:]
    print(f"{name}: {len(rows):,} rows, columns {header}")

    df = pd.DataFrame(
        {"text": [r[6].strip() for r in rows], "rating": [int(r[2]) for r in rows]}
    )
    df = df[df["text"].str.len() > 0]
    df["label"] = (df["rating"] >= 4).astype(int)
    df = df[["text", "label", "rating"]]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False, compression="zstd")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    print("label balance:", df["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
