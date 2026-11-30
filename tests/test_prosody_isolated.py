"""Issue 12: one-syllable Mandarin utterances are scored at several assumed pitch registers.
Runs the shipped tone model directly (no ZIPA needed: without activations its ZIPA stream is off)."""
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
def test_one_syllable_never_scores_lower(scorer, monkeypatch, seg, tone):
    wav = _wav([seg])
    ref, spans, tr = _ref([tone]), _spans(1), track(_wav([seg]))
    on = scorer.score(wav, ref, spans, track=tr)[0]
    monkeypatch.setenv("PRONUNCIADA_TONE_ISOLATED", "0")
    off = scorer.score(wav, ref, spans, track=tr)[0]
    assert abs(sum(on["tone_probs"]) - 1) < 1e-5 and 1 <= on["tone_heard"] <= 5
    # the unshifted input is one of the variants and Platt scaling is increasing
    assert on["tone_prob"] >= off["tone_prob"] - 1e-9
    assert 0.0 <= on["tone_prob"] <= 1.0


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
