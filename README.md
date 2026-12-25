# Arabic Hotel-Review Sentiment Analysis

Classifies an Arabic hotel review as positive or negative with a bidirectional
LSTM, in TensorFlow/Keras.

**94.9% accuracy and 94.9% macro F1 on 10,393 held-out reviews.** A TF-IDF +
logistic-regression baseline gets 94.1% on the same split, so the LSTM is a real
but small gain over a linear model on this corpus.

![Confusion matrix on the held-out test split](reports/confusion_matrix.png)

## The data

[HARD](https://github.com/elnagara/HARD-Arabic-Dataset) (Hotel Arabic-Reviews
Dataset): 105,698 Arabic hotel reviews collected from Booking.com and rated 1,
2, 4 or 5 stars. Three-star reviews are not part of the balanced set, so the
task is strictly binary. Ratings 4 and 5 are positive, 1 and 2 are negative, and
the two classes are exactly equal at 52,849 reviews each.

After normalising the Arabic and dropping duplicate reviews, 103,927 remain.
HARD publishes no train/test split, so `src/data.py` makes a stratified
80 / 10 / 10 split from a fixed seed: 83,141 train, 10,393 validation, 10,393
test. The test split is touched once, by `src/evaluate.py`.

Provenance, citation and licence notes are in [data/README.md](data/README.md).

## Model

```
Embedding(30,000 x 64)
Bidirectional LSTM(64)
Dropout 0.4
Dense(32, relu)
Dense(1, sigmoid)
```

1,990,209 parameters. Adam at 1e-3, binary cross-entropy, batch 256, reviews
padded or truncated to 80 tokens, early stopping on validation accuracy.

Text is normalised before tokenising: NFKC, diacritics and tatweel removed,
alef forms unified (أ إ آ ا), alef maqsura unified (ى ي), URLs dropped. This
shrinks the vocabulary and lets the model share statistics between spellings of
the same word.

## Results

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Bidirectional LSTM | **0.9485** | **0.9485** |
| TF-IDF (1-2 grams) + logistic regression | 0.9411 | 0.9411 |

Per class, LSTM:

| Class | Precision | Recall | F1 | Reviews |
| --- | --- | --- | --- | --- |
| negative | 0.958 | 0.939 | 0.948 | 5,213 |
| positive | 0.940 | 0.958 | 0.949 | 5,180 |

Errors: 318 negative reviews called positive, 217 positive called negative.

The linear baseline leans on the words you would hope for: جيد، استثنائي، رائع،
ممتاز on the positive side, ضعيف، مخيب، سيئة، سيء on the negative side. The LSTM
does not find a different signal so much as it handles phrasing and negation a
little better, and that is worth about 0.7 points here.

## What it gets wrong

Of the six most confident mistakes, all six are reviews whose star rating and
text disagree:

| Rating | Review text | Model said |
| --- | --- | --- |
| negative | `"ممتاز". ممتاز. حسن التعامل` ("excellent, good treatment") | positive, 0.995 |
| negative | `"اقامه رائعة". الموقع رائع والفندق جميل وتعامل ممتاز ...` ("great stay", then praise, then a complaint about the breakfast charge) | positive, 0.997 |
| positive | `لم يعجبني ازعاج في المصاعد والاستقبال ...` ("I did not like the noise at the lifts and the reception ...") | negative, 0.994 |

In the first two the reviewer praised the hotel and still left a low rating. No
model can learn both sides of that. The rest of the errors look similar: mixed
reviews, sarcasm, and reviews whose one-line headline pulls against the body.
That is close to the ceiling this corpus supports.

## Limitations

- **Hotel reviews only.** This is a hotel-review model, not a general Arabic
  sentiment model. It does well on the vocabulary of travel reviews and less
  well on unrelated text.
- **Binary.** The dataset has no neutral class, so everything lands on one side.
- **Truncation.** 80 tokens cuts 3.2% of reviews short.
- **Headlines.** Booking.com puts a short quoted headline at the start of each
  review. It is part of the text. It helps when it matches the body and hurts
  when it does not.
- **Small training budget.** The reference run is 2 epochs, about 80 seconds on a
  CPU. More epochs help a little and then overfit; the defaults in `src/train.py`
  allow 6 with early stopping.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.train --epochs 2      # writes artifacts/ (about 80 s on CPU)
python -m src.evaluate              # accuracy, per-class report, reports/metrics_lstm.json
python -m src.baseline              # the TF-IDF comparison, about 15 s

python -m src.predict --text "الغرفة نظيفة والطاقم متعاون جدا"
python -m src.predict --text "الخدمة سيئة والمكان غير نظيف" --json
```

`artifacts/` is not committed. Run `src.train` once and `src.predict` works.

## Layout

```
data/hard_balanced.parquet   the corpus (text, label, rating)
data/README.md               where it comes from
scripts/download_data.py     re-download and rebuild the parquet
src/text.py                  Arabic normalisation
src/data.py                  loading, de-duplication, the 80/10/10 split
src/tokenization.py          saving and loading the vocabulary
src/model.py                 the Keras model
src/train.py                 training
src/evaluate.py              test-set metrics and the confusion matrix
src/baseline.py              TF-IDF + logistic regression
src/predict.py               predict one or more reviews
tests/test_text.py           normalisation tests
reports/                     measured metrics and the confusion matrix
```

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Citation

```bibtex
@incollection{elnagar2018hard,
  title     = {Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications},
  author    = {Elnagar, Ashraf and Khalifa, Yasser S. and Einea, Anas},
  booktitle = {Intelligent Natural Language Processing: Trends and Applications},
  series    = {Studies in Computational Intelligence},
  volume    = {740},
  pages     = {35--52},
  year      = {2018},
  publisher = {Springer},
  doi       = {10.1007/978-3-319-67056-0_3}
}
```
