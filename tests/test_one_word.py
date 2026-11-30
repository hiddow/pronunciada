"""A prompt of one word: the sentence scores follow the word (scorer._one_word)."""
from types import SimpleNamespace

import numpy as np
import pytest

from pronunciada.scorer import _one_word

HEADS = {"accuracy": 0.78, "fluency": 0.92, "prosodic": 0.88, "total": 0.76}


def test_wrong_word_lowers_the_sentence():
    # "tie" said as "tea": the word is rejected, the sentence heads alone said 0.78
    prob, sc = _one_word(SimpleNamespace(prob=0.03), np.array([5.9]), HEADS)
    assert prob == pytest.approx(0.03)
    assert sc["accuracy"] == pytest.approx(0.59)
    assert sc["total"] == pytest.approx(0.76 - 0.19)
    assert sc["fluency"] == HEADS["fluency"] and sc["prosodic"] == HEADS["prosodic"]


def test_word_accuracy_never_raises_the_sentence():
    prob, sc = _one_word(SimpleNamespace(prob=0.9), np.array([9.8]), HEADS)
    assert prob == pytest.approx(0.9)
    assert sc == HEADS


def test_missing_word_accuracy_keeps_the_heads():
    prob, sc = _one_word(SimpleNamespace(prob=0.4), None, HEADS)
    assert prob == pytest.approx(0.4) and sc == HEADS
    prob, sc = _one_word(SimpleNamespace(prob=0.4), np.array([np.nan]), HEADS)
    assert sc == HEADS
