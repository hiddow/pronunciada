"""Issue 12: one-syllable Mandarin utterances: the sequence model at several assumed pitch
registers, read by the isolated-syllable head (pronunciada.prosody.isolated).
Runs the shipped models directly (no ZIPA needed: without activations its ZIPA stream is off)."""
import numpy as np
import pytest

from pronunciada import prosody as PR
from pronunciada.prosody.f0 import track
from pronunciada.prosody.features import N_FEAT
from pronunciada.types import RefPhone, RefSyllable, RefWord, Reference

SR = 16000


def _wav(segments, lead=0.3, gap=0.05):
    out = [np.zeros(int(lead * SR))]
    for f0, f1, d in segments:
        n = int(d * SR)
        ph = 2 * np.pi * np.cumsum(np.linspace(f0, f1, n)) / SR
        x = sum(np.sin(k * ph) / k for k in range(1, 8))
        out += [0.2 * x / np.abs(x).max(), np.zeros(int(gap * SR))]
    out.append(np.zeros(int(lead * SR)))
    return np.concatenate(out).astype(np.float32)


def _ref(tones):
    phones, syls = [], []
    for i, t in enumerate(tones):
        phones += [RefPhone("m", 0, i), RefPhone("a", 0, i, is_nucleus=True)]
        syls.append(RefSyllable(0, (2 * i, 2 * i + 2), text="a", tone=t))
    return Reference("zh", "x", [RefWord("x", (0, len(tones)), (0, 2 * len(tones)))], syls, phones)


def _spans(n, start=16, per=14):
    """ZIPA-frame spans per phone: a short onset, then a one-frame (peaky) nucleus."""
    out = []
    for i in range(n):
        a = start + i * per
        out += [(a, a + 2), (a + 3, a + 4)]
    return out


@pytest.fixture(scope="module")
def scorer():
    return PR.ProsodyScorer("zh")


def test_isolated_variants_shift_only_log_f0():
    f = np.random.default_rng(0).standard_normal((40, N_FEAT)).astype(np.float32)
    f[:3, 0] = 4.8
    vs = PR.isolated_variants(f)
    assert len(vs) == len(PR.ISOLATED_OFFSETS) and 0.0 in PR.ISOLATED_OFFSETS
    for c, v in zip(PR.ISOLATED_OFFSETS, vs):
        np.testing.assert_array_equal(v[:, 1:], f[:, 1:])
        np.testing.assert_allclose(v[:, 0], np.clip(f[:, 0] + c, -5, 5), rtol=0, atol=1e-6)
    assert vs[-1][:3, 0].max() == 5.0                           # clipped like frame_features


@pytest.mark.parametrize("seg,tone", [((260, 262, 0.5), 1), ((180, 260, 0.45), 2),
                                      ((230, 170, 0.5), 3), ((300, 160, 0.4), 4)])
def test_register_mode_never_scores_lower(scorer, monkeypatch, seg, tone):
    wav = _wav([seg])
    ref, spans, tr = _ref([tone]), _spans(1), track(_wav([seg]))
    monkeypatch.setenv("PRONUNCIADA_TONE_ISOLATED", "register")
    on = scorer.score(wav, ref, spans, track=tr)[0]
    monkeypatch.setenv("PRONUNCIADA_TONE_ISOLATED", "0")
    off = scorer.score(wav, ref, spans, track=tr)[0]
    assert abs(sum(on["tone_probs"]) - 1) < 1e-5 and 1 <= on["tone_heard"] <= 5
    # the unshifted input is one of the variants and Platt scaling is increasing
    assert on["tone_prob"] >= off["tone_prob"] - 1e-9
    assert 0.0 <= on["tone_prob"] <= 1.0


def _citation(tone):
    """Clean synthetic citation contours: 55, 35, 214, 51."""
    if tone != 3:
        return _wav([{1: (220, 222, 0.5), 2: (160, 240, 0.45), 4: (320, 150, 0.3)}[tone]])
    n = int(0.25 * SR)
    f = np.concatenate([np.linspace(210, 150, n), np.linspace(150, 230, n)])
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 8))
    return np.concatenate([np.zeros(4800), 0.2 * x / np.abs(x).max(), np.zeros(4800)]).astype(np.float32)


@pytest.mark.parametrize("tone", [1, 2, 3, 4])
def test_head_reads_citation_contours(scorer, tone):
    wav = _citation(tone)
    o = scorer.score(wav, _ref([tone]), _spans(1), track=track(wav))[0]
    assert o["tone_heard"] == tone and o["tone_prob"] > 0.8
    assert len(o["tone_probs"]) == 5 and abs(sum(o["tone_probs"]) - 1) < 1e-5 and o["tone_probs"][4] == 0.0
    # and a wrong expected tone is rejected
    wrong = 2 if tone == 3 else 3
    w = scorer.score(wav, _ref([wrong]), _spans(1), track=track(wav))[0]
    assert w["tone_prob"] < 0.5


def test_head_model_file_matches_features():
    from pronunciada.prosody import DATA
    from pronunciada.prosody import isolated as ISO

    assert ISO.available(DATA) and (DATA / "tone_zh_isolated.npz").stat().st_size < 2_000_000
    _, meta = ISO._model(str(DATA))
    assert meta["n_features"] == ISO.N_FEATURES
    x = np.zeros(ISO.N_FEATURES)
    p, shift = ISO.predict(x, DATA)
    assert p.shape == (4,) and abs(p.sum() - 1) < 1e-9 and np.isfinite(shift)
    f = ISO.features(np.full((5, 5), 0.2), np.zeros(40), np.zeros(40, bool), np.zeros(40), 10, 20)
    assert f.shape == (ISO.N_FEATURES,) and f[-1] == 1.0          # no voicing: flagged, contour zero


def test_neutral_tone_falls_back_to_register_path(scorer, monkeypatch):
    wav = _citation(1)
    ref, spans, tr = _ref([5]), _spans(1), track(wav)
    a = scorer.score(wav, ref, spans, track=tr)[0]
    monkeypatch.setenv("PRONUNCIADA_TONE_ISOLATED", "register")
    b = scorer.score(wav, ref, spans, track=tr)[0]
    assert a == b


def test_switch_off_restores_the_single_pass(scorer, monkeypatch):
    wav = _wav([(260, 262, 0.5)])
    ref, spans = _ref([1]), _spans(1)
    tr = track(wav)
    monkeypatch.setenv("PRONUNCIADA_TONE_ISOLATED", "0")
    off = scorer.score(wav, ref, spans, track=tr)[0]
    from pronunciada.prosody.features import frame_features, syllable_windows

    feats = frame_features(tr)
    wins = syllable_windows(ref, spans, len(feats))
    feats = scorer.extend_features(feats, wav)
    feats = np.concatenate([feats, scorer.zemb_frames(ref, spans, wins, None, len(feats))], 1)
    legacy = scorer.score_features(feats, wins, ref)[0]
    assert off == legacy


def test_longer_utterances_are_unchanged(scorer, monkeypatch):
    segs = [(260, 262, 0.3), (180, 260, 0.3), (230, 170, 0.3)]
    wav = _wav(segs)
    ref, spans = _ref([1, 2, 3]), _spans(3, per=18)
    tr = track(wav)
    on = scorer.score(wav, ref, spans, track=tr)
    monkeypatch.setenv("PRONUNCIADA_TONE_ISOLATED", "0")
    off = scorer.score(wav, ref, spans, track=tr)
    assert on == off
