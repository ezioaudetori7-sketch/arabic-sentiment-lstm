# Data

`hard_balanced.parquet` holds 105,698 Arabic hotel reviews, the balanced half of
the [Hotel Arabic-Reviews Dataset (HARD)](https://github.com/elnagara/HARD-Arabic-Dataset).

| Column | Meaning |
| --- | --- |
| `text` | the review as published, UTF-8, no cleaning applied |
| `label` | 1 for a positive review, 0 for a negative one |
| `rating` | the star rating the reviewer left: 1, 2, 4 or 5 |

Ratings 4 and 5 map to `label = 1`, ratings 1 and 2 map to `label = 0`. The
corpus contains no 3-star reviews, so the classes are exactly balanced at 52,849
each. Reviews were collected from Booking.com in June and July 2016, and are
written in a mix of Modern Standard Arabic and dialect.

Cleaning happens at load time in `src/data.py`, not in this file, so the parquet
stays close to what was published: Arabic normalisation, drop empty rows, drop
exact duplicate reviews, and drop reviews that carry both labels. That leaves
103,927 rows.

Rebuild the file with:

```bash
python -m scripts.download_data
```

## Licence and citation

HARD is published for research use. The dataset repository asks that you cite:

    Elnagar A., Khalifa Y.S., Einea A. (2018) Hotel Arabic-Reviews Dataset
    Construction for Sentiment Analysis Applications. In: Shaalan K., Hassanien A.,
    Tolba F. (eds) Intelligent Natural Language Processing: Trends and Applications.
    Studies in Computational Intelligence, vol 740, pp: 35-52. Springer.
    doi: 10.1007/978-3-319-67056-0_3

The upstream repository does not ship a licence file. If you plan to use this
data commercially, check the terms with the authors first, and note that the
review text originates from Booking.com users.
