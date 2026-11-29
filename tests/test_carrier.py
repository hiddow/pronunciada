"""Native carrier speech before a lone short French word (issue #10)."""
import numpy as np
import pytest

from pronunciada.audio import (CARRIER_MAX_SPEECH_S, EDGE_FRAME, SAMPLE_RATE, carriers, edge_pad,
                               speech_frames)


def _speech(seconds, amp=0.3, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(seconds * SAMPLE_RATE)) * amp).astype(np.float32)


def _sil(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), np.float32)


def _bare_scorer(lang):
    from pronunciada.scorer import Scorer

    sc = object.__new__(Scorer)       # _carriers needs only the language, not the model
    sc.lang = lang
    return sc


def _rms(w):
    lead, trail, n = speech_frames(w)
    s = w[lead * EDGE_FRAME:(n - trail) * EDGE_FRAME].astype(np.float64)
    return float(np.sqrt((s * s).mean()))


def test_shipped_french_carriers():
    cs = carriers("fr")
    assert len(cs) == 6
    for c in cs:
        assert c.dtype == np.float32 and len(c) % EDGE_FRAME == 0
        assert 1.0 <= len(c) / SAMPLE_RATE <= 2.0
        assert np.isfinite(c).all() and speech_frames(c) is not None
    assert carriers("en") == [] and carriers("de") == []


def test_speech_frames_matches_edge_pad():
    wav = np.concatenate([_sil(0.2), _speech(0.6), _sil(0.1)])
    lead, trail, n = speech_frames(wav)
    assert (lead, trail, n) == (10, 5, 45)
    assert speech_frames(np.zeros(SAMPLE_RATE, np.float32)) is None
    assert speech_frames(np.zeros(10, np.float32)) is None
    assert edge_pad(_speech(0.6)) == (15, 15)


def test_only_short_french_clips_get_carriers(monkeypatch):
    monkeypatch.delenv("PRONUNCIADA_CARRIER", raising=False)
    monkeypatch.delenv("PRONUNCIADA_CARRIER_MAX", raising=False)
    fr = _bare_scorer("fr")
    word = np.concatenate([_sil(0.5), _speech(0.6, amp=0.05), _sil(0.5)])   # silence does not count
    cs = fr._carriers(word)
    assert len(cs) == 6
    # each carrier is played at the clip's speech level
    assert all(abs(_rms(c) / _rms(word) - 1) < 0.02 for c in cs)
    assert fr._carriers(_speech(CARRIER_MAX_SPEECH_S + 0.2)) == []          # a sentence: untouched
    assert fr._carriers(np.zeros(SAMPLE_RATE, np.float32)) == []
    assert _bare_scorer("en")._carriers(word) == []
    monkeypatch.setenv("PRONUNCIADA_CARRIER", "0")
    assert fr._carriers(word) == []


@pytest.mark.model
def test_carrier_keeps_the_clip_timeline(monkeypatch):
    import pronunciada

    monkeypatch.delenv("PRONUNCIADA_CARRIER", raising=False)
    word = np.concatenate([_sil(0.05), _speech(0.5, amp=0.1), _sil(0.05)])
    sc = pronunciada.Scorer("fr", threads=2)
    lp, fb, emb = sc._posteriors(word, {})
    assert len(lp) == sc.am.num_output_frames(len(fb))
    assert all(len(v) == len(lp) for v in (emb or {}).values())
    sc._lp_cache.clear()
    monkeypatch.setenv("PRONUNCIADA_CARRIER", "0")
    off = sc._posteriors(word, {})[0]
    assert off.shape == lp.shape and not np.array_equal(off, lp)
    res = sc.score(word, "vingt")
    assert all(0.0 <= w.start <= w.end <= len(word) / SAMPLE_RATE + 0.05 for w in res.words)


@pytest.mark.model
def test_sentence_length_clip_is_bit_identical(monkeypatch):
    import pronunciada

    wav = np.concatenate([_sil(0.3), _speech(2.0, amp=0.1), _sil(0.3)])
    sc = pronunciada.Scorer("fr", threads=2)
    monkeypatch.delenv("PRONUNCIADA_CARRIER", raising=False)
    on = sc._posteriors(wav, {})[0].copy()
    sc._lp_cache.clear()
    monkeypatch.setenv("PRONUNCIADA_CARRIER", "0")
    assert np.array_equal(on, sc._posteriors(wav, {})[0])
