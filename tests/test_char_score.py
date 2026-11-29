"""Mandarin per-character score (pronunciada/char_score.py, SyllableResult.prob)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pronunciada import char_score as CS


def _ref():
    # two words: "ma1 ma5" (m a | m a) and a toneless syllable "n"
    ph = [NS(is_nucleus=False), NS(is_nucleus=True), NS(is_nucleus=False), NS(is_nucleus=True), NS(is_nucleus=True)]
    syl = [NS(tone=1, phones=(0, 2)), NS(tone=5, phones=(2, 4)), NS(tone=None, phones=(4, 5))]
    words = [NS(syllables=(0, 2), phones=(0, 4)), NS(syllables=(2, 3), phones=(4, 5))]
    return NS(phones=ph, syllables=syl, words=words)


def test_feature_layout():
    ref = _ref()
    ev = NS(slots=[NS(start_frame=2 * i, end_frame=2 * i + 2) for i in range(5)])
    tab = {"llr_sub": np.array([-1.0, -2.0, -3.0, -4.0, -5.0]), "z_llr_sub": np.zeros(5), "peak_post": np.full(5, 0.9)}
    pros = [{"tone_probs": [0.6, 0.1, 0.1, 0.1, 0.1], "tone_prob": 0.8}, {"tone_probs": [0.2] * 5, "tone_prob": 0.5}, {}]
    X = CS.features(ref, ev, tab, np.array([0.9, 0.8, 0.7, 0.6, 0.5]), pros, [(0.7, 0.99, None), (0.9, None, None)])
    assert X.shape == (3, len(CS.NUM)) and len(set(CS.NUM)) == len(CS.NUM)
    f = dict(zip(CS.NUM, X[0]))
    assert np.isclose(f["t_logit"], np.log(0.8 / 0.2)) and f["t_exp1"] == 1 and f["t_prev0"] == 1 and f["t_next5"] == 1
    assert f["first"] == 1 and f["last"] == 0 and f["pos"] == 0 and np.isclose(f["log_frames"], np.log1p(4))
    assert np.isclose(f["on_min"], np.log(0.9 / 0.1)) and np.isclose(f["nu_min"], np.log(0.8 / 0.2)) and np.isnan(f["co_min"])
    assert f["llr_min"] == -2.0 and f["on_llr"] == -1.0 and f["nu_llr"] == -2.0 and f["n_ph"] == 2
    assert f["has_on"] == 1 and f["has_co"] == 0 and f["w_nsyl"] == 2
    assert np.isclose(f["w_sounds"], np.log(0.7 / 0.3)) and np.isclose(f["w_present"], np.log(0.99 / 0.01))
    assert np.isclose(f["w_contrast"], np.log((1 - 1e-6) / 1e-6))          # no contrast factor = 1
    g = dict(zip(CS.NUM, X[1]))
    assert g["t_exp5"] == 1 and g["t_prev1"] == 1 and g["t_next0"] == 1 and g["pos"] == 0.5   # a toneless neighbour counts as none
    assert np.isnan(X[2]).all()                                             # no tone: not scored


def test_off_switch_and_other_languages(monkeypatch):
    from pronunciada import calibrate as C

    cfg = C.config()
    assert cfg["char_score"] == {"zh": "char_zh"}
    assert CS.load("en", cfg) is None and CS.load("zh", cfg) is not None
    monkeypatch.setenv("PRONUNCIADA_CHAR_SCORE", "0")
    assert CS.load("zh", cfg) is None


def test_error_prob_skips_unscored_rows():
    from pronunciada import calibrate as C

    m = CS.load("zh", C.config())
    X = np.full((3, len(CS.NUM)), np.nan)
    X[1] = 0.0
    p = m.error_prob(X)
    assert p[0] is None and p[2] is None and 0.0 <= p[1] <= 1.0


@pytest.mark.model
def test_scorer_reports_it(tmp_path, monkeypatch):
    import pronunciada
    from tests.test_prosody_runtime import _say

    text = "今天天气很好，我们一起去公园散步吧。"
    wav = _say(text, "Tingting", tmp_path)
    sc = pronunciada.Scorer("zh", threads=2)
    res = sc.score((wav, 16000), text)
    syl = [s for w in res.words for s in w.syllables]
    p = [s.prob for s in syl]
    assert all(v is not None and 0.0 <= v <= 1.0 for v in p)
    assert np.mean([v > 0.5 for v in p]) > 0.6                 # a TTS voice reads it correctly
    # it does not move with strictness; the word probability does
    strict = sc.rescore(res, 1.0)
    assert [s.prob for w in strict.words for s in w.syllables] == p
    # the same audio against a text with wrong tones: the changed characters score lower
    bad = sc.score((wav, 16000), "今天天气很号，我们一起去公元散步吧。")
    pb = [s.prob for w in bad.words for s in w.syllables]
    changed = [i for i, (a, b) in enumerate(zip(text.replace("，", "").replace("。", ""), "今天天气很号我们一起去公元散步吧")) if a != b]
    assert len(changed) == 2 and len(pb) == len(p)
    assert np.mean([pb[i] for i in changed]) < np.mean([p[i] for i in changed]) - 0.2
    # off: no per-character score, nothing else changes; other languages never have one
    monkeypatch.setenv("PRONUNCIADA_CHAR_SCORE", "0")
    off = pronunciada.Scorer("zh", threads=2).score((wav, 16000), text)
    assert all(s.prob is None for w in off.words for s in w.syllables)
    assert [w.prob for w in off.words] == [w.prob for w in res.words] and off.prob == res.prob and off.scores == res.scores
