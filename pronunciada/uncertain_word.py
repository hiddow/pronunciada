"""Words whose reference pronunciation is a guess need stronger evidence before they are flagged.

For three kinds of word the text front-end cannot be sure how the word is said: a word that is not in
the dictionary and was read by letter rules, a number (several standard readings) and an upper-case
abbreviation. Native speakers are flagged on such words far more often than on dictionary words
(FLEURS validation, share of words below 0.6: English 26 % against 2.6 %, Spanish 12 % against 1.2 %,
French 17 % against 1.8 %, German 17 % against 2.4 %, Italian 8 % against 1.5 %, Portuguese 11 % against
1.8 %, Russian 27 % against 2.2 %). For a language listed in config "uncertain_word", the word
probability of such a word is moved towards acceptance by that many log-odds.

The value per language is the largest on the grid 1 / 1.5 / 2 / 3 / 4 at which a clearly different word,
given the same shift, is still caught 95 % of the time on that language's tuning clips: English 2,
Spanish 3, French 2, German 2, Italian 1, Portuguese 2, Russian 1.5. The cost is known and accepted: a
word of these kinds that is only one sound off is caught less often (English: 70 % of the time where it
was 87 %). Only WordResult.prob changes. PRONUNCIADA_UNCERTAIN_WORD=0 turns it off.
"""
from __future__ import annotations

import math
import os
import re

import numpy as np

_DIGIT = re.compile(r"\d")


def shift_for(lang: str, cfg: dict) -> float | None:
    v = cfg.get("uncertain_word", {}).get(lang)
    if v is None or os.environ.get("PRONUNCIADA_UNCERTAIN_WORD", "1") == "0":
        return None
    return float(v)


def flags(ref) -> np.ndarray:
    """Per reference word: a number, an upper-case abbreviation, or read by letter rules."""
    from .word_lang import oov_words

    oov = oov_words(ref)
    # an upper-case word is an abbreviation only in a text that also has lower-case letters
    # (a prompt written in capitals throughout says nothing)
    mixed = any(ch.islower() for w in ref.words for ch in w.text)
    return np.array([bool(o) or bool(_DIGIT.search(w.text)) or (mixed and len(w.text) > 1 and w.text.isupper())
                     for w, o in zip(ref.words, oov)], bool)


def apply(prob: float, shift: float) -> float:
    if not 0.0 < prob < 1.0:
        return prob
    p = min(max(prob, 1e-6), 1 - 1e-6)
    return 1.0 / (1.0 + math.exp(-(math.log(p / (1 - p)) + shift)))
