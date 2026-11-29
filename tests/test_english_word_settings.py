"""English settings of 29 November 2026: rank-order head for the reported sound score, reliability-weighted
stress factor, and the leniency for words whose reference pronunciation is a guess."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pronunciada import uncertain_word as UW


def test_uncertain_flags_and_shift():
    ref = NS(words=[NS(text="The"), NS(text="2005"), NS(text="NASA"), NS(text="Kashiwazaki"), NS(text="I"), NS(text="1,000th")],
             warnings=["oov:kashiwazaki"])
    assert UW.flags(ref).tolist() == [False, True, True, True, False, True]
    caps = NS(words=[NS(text="WE"), NS(text="CALL"), NS(text="IT"), NS(text="BEAR")], warnings=[])
    assert not UW.flags(caps).any()                     # a prompt in capitals throughout has no abbreviations
    assert np.isclose(UW.apply(0.5, 2.0), 1 / (1 + np.exp(-2.0)))
    assert UW.apply(0.0, 2.0) == 0.0 and UW.apply(1.0, 2.0) == 1.0           # an unsaid word stays unsaid
    assert UW.apply(0.2, 2.0) > 0.2


def test_uncertain_shift_config(monkeypatch):
    from pronunciada import calibrate as C

    cfg = C.config()
    assert UW.shift_for("en", cfg) == 2.0 and UW.shift_for("es", cfg) == 3.0 and UW.shift_for("ja", cfg) is None
    monkeypatch.setenv("PRONUNCIADA_UNCERTAIN_WORD", "0")
    assert UW.shift_for("en", cfg) is None


def test_stress_rel_languages(monkeypatch):
    from pronunciada import stress_rel as SR

    assert SR.params("en") is not None and SR.params("de") is not None and SR.params("es") is not None
    assert SR.params("it") is None and SR.params("pt") is None and SR.params("ru") is None      # the rule picked nothing for them
    assert SR.params("en")["shift"] == 1.0
    monkeypatch.setenv("PRONUNCIADA_STRESS_REL", "0")
    assert SR.params("en") is None and SR.params("de") is None


@pytest.mark.model
def test_reported_sound_score_only(tts, monkeypatch):
    import pronunciada

    text = "The quick brown fox jumps over the lazy dog"
    wav = tts(text)
    sc = pronunciada.Scorer("en", threads=2)
    assert sc.sound_rank is not None and sc.sound_rank_weight == 0.3
    res = sc.score((wav, 16000), text)
    new = np.asarray(sc.details(res)["phone_score"], float)
    assert np.all((new >= 0) & (new <= 2))
    monkeypatch.setenv("PRONUNCIADA_SOUND_RANK", "0")
    old_sc = pronunciada.Scorer("en", threads=2)
    assert old_sc.sound_rank is None
    old_res = old_sc.score((wav, 16000), text)
    assert not np.allclose(new, np.asarray(old_sc.details(old_res)["phone_score"], float))
    # nothing else reads it: probabilities, the 0-10 word scores and the sentence scores are the same
    assert [w.prob for w in res.words] == [w.prob for w in old_res.words] and res.prob == old_res.prob
    assert res.scores == old_res.scores
    assert np.allclose(sc.details(res)["word_score"], old_sc.details(old_res)["word_score"]) if "word_score" in sc.details(res) else True
    assert pronunciada.Scorer("de", threads=2).sound_rank is None


@pytest.mark.model
def test_word_settings_change_the_word_probability_only(tts, monkeypatch):
    import pronunciada

    text = "In 2005 the NASA director visited Kashiwazaki"
    wav = tts(text)
    on = pronunciada.Scorer("en", threads=2).score((wav, 16000), text)
    monkeypatch.setenv("PRONUNCIADA_UNCERTAIN_WORD", "0")
    monkeypatch.setenv("PRONUNCIADA_STRESS_REL", "0")
    off = pronunciada.Scorer("en", threads=2).score((wav, 16000), text)
    assert [w.stress_prob for w in on.words] == [w.stress_prob for w in off.words]
    assert [w.sounds_prob for w in on.words] == [w.sounds_prob for w in off.words]
    assert [s.stress_prob for w in on.words for s in w.syllables] == [s.stress_prob for w in off.words for s in w.syllables]
    assert on.scores == off.scores and on.prob == off.prob
    by = {w.text: (w.prob, v.prob) for w, v in zip(on.words, off.words)}
    assert by["2005"][0] >= by["2005"][1] and by["NASA"][0] >= by["NASA"][1]
    assert any(a != b for a, b in by.values())
