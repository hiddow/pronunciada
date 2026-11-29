"""Words whose reference pronunciation is a guess need stronger evidence before they are flagged.

For three kinds of word the text front-end cannot be sure how the word is said: a word that is not in
the dictionary and was read by letter rules, a number (several standard readings) and an upper-case
abbreviation. On native English recordings (FLEURS validation) such words were flagged 26 % of the
time, dictionary words 2.6 %. For a language listed in config "uncertain_word", the word probability
of such a word is moved towards acceptance by that many log-odds.

English: 2.0, the largest value on the grid 1 / 1.5 / 2 / 3 / 4 at which a clearly different word, given the
same shift, is still caught 95 % of the time (96 %; a word one sound off: 70 %, from 87 %). Native words of
these kinds are then flagged 12 % of the time. Only WordResult.prob changes. PRONUNCIADA_UNCERTAIN_WORD=0
turns it off.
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
