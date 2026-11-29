"""The nativeness score and its use in the sentence total (German, Spanish, French)."""
import json

import numpy as np
import pytest

from pronunciada.nativeness import Nativeness, penalty


def test_penalty_ramp():
    assert penalty(0.5, -1.0, 2.0, 1.0) == 0.0            # native-like: nothing
    assert penalty(-1.0, -1.0, 2.0, 1.0) == 0.0
    assert penalty(-2.0, -1.0, 2.0, 1.0) == 0.5           # half way down the ramp
    assert penalty(-3.0, -1.0, 2.0, 1.0) == 1.0
    assert penalty(-9.0, -1.0, 2.0, 1.0) == 1.0           # never more than the maximum


def test_reference_units(tmp_path):
    p = tmp_path / "n.npz"
    meta = {"layers": ["a", "b"], "reference": {"de": [1.0, 2.0]}}
    np.savez(p, mu=np.zeros(4, np.float32), sd=np.ones(4, np.float32), W=np.array([1, 0, 0, 1], np.float32),
             b=np.array([0.5]), meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    n = Nativeness(p)
    pooled = {"a": np.array([2.0, 9.0]), "b": np.array([9.0, 0.5])}
    assert n.u(pooled, "de") == pytest.approx((2.0 + 0.5 + 0.5 - 1.0) / 2.0)
    assert n.u(pooled, "xx") is None and n.u({"a": pooled["a"]}, "de") is None and n.u(None, "de") is None


@pytest.mark.model
def test_sentence_total_adjustment_and_switch(tts, monkeypatch):
    import pronunciada

    en = pronunciada.Scorer("en", threads=2)                             # English: the output, no adjustment
    assert en.nativeness is not None and en.nativeness_adjust is None
    r_en = en.score((tts("The quick brown fox jumps over the lazy dog"), 16000), "The quick brown fox jumps over the lazy dog")
    assert 0.0 <= r_en.nativeness <= 1.0 and "nativeness" in r_en.to_dict()
    text = "Der schnelle braune Fuchs springt über den faulen Hund"
    wav = tts(text)                       # an English voice reading German: not native-like
    sc = pronunciada.Scorer("de", threads=2)
    assert sc.nativeness is not None and sc.nativeness_adjust["max"] == 1.0
    res = sc.score((wav, 16000), text)
    u = res._pronunciada["nativeness_u"]
    assert u is not None and np.isfinite(u)
    assert res.nativeness == pytest.approx(sc.nativeness.prob(u)) and 0.0 <= res.nativeness <= 1.0
    monkeypatch.setenv("PRONUNCIADA_NATIVENESS", "0")
    off = pronunciada.Scorer("de", threads=2)
    assert off.nativeness is None
    old = off.score((wav, 16000), text)
    assert old.nativeness is None
    a = sc.nativeness_adjust
    want = max(old.scores["total"] * 10 - penalty(u, a["start"], a["width"], a["max"]), 0.0) / 10
    assert res.scores["total"] == pytest.approx(want, abs=1e-6)
    for k in ("accuracy", "fluency", "prosodic"):                         # only the total reads it
        assert res.scores[k] == old.scores[k]
    assert res.prob == old.prob and [w.prob for w in res.words] == [w.prob for w in old.words]
