"""Arabic text normalisation.

Hotel reviews are far cleaner than tweets, but the corpus still mixes
diacritics, tatweel and several spellings of the same letter (أ إ آ ا,
ى ي). Normalising before tokenising shrinks the vocabulary and lets the model
share statistics between spellings of one word.
"""

from __future__ import annotations

import re
import unicodedata

# Harakat / tanwin / shadda / sukun and the Quranic annotation marks.
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_WHITESPACE = re.compile(r"\s+")
_ALEF_FORMS = re.compile(r"[\u0622\u0623\u0625\u0671]")  # آ أ إ ٱ -> ا
TATWEEL = "\u0640"


def normalize_arabic(text: str) -> str:
    """Return a normalised copy of one review.

    Steps: Unicode NFKC, drop URLs, drop diacritics and tatweel, unify alef
    forms and alef maqsura, collapse whitespace. Punctuation and emoji are kept:
    the tokeniser decides what to do with them.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _URL.sub(" ", text)
    text = _DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = _ALEF_FORMS.sub("\u0627", text)
    text = text.replace("\u0649", "\u064A")  # ى -> ي
    return _WHITESPACE.sub(" ", text).strip()
