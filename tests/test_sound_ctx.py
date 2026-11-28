"""English 0-2 sound score from the neighbour-context model (sound_E2)."""
import numpy as np
import pytest

from pronunciada.sound_emb import SoundCtx


def test_context_layout(tmp_path):
    d = 4
    p = tmp_path / "x_ctx.npz"
    W = np.zeros((3 * d, 3), np.float32)
    W[0, 0] = 1.0            # previous sound, first dimension
    W[d, 1] = 1.0            # the sound itself
    W[2 * d, 2] = 1.0        # next sound
    np.savez(p, mu=np.zeros(3 * d, np.float32), sd=np.ones(3 * d, np.float32), W=W, b=np.zeros(3, np.float32))
    V = np.arange(12, dtype=np.float32).reshape(3, d)          # first dimensions: 0, 4, 8
    f = SoundCtx(p).features(V)
    assert f["ctx_proj"].tolist() == [0.0, 0.0, 4.0]           # zeros before the first sound
    assert f["ctx_any"].tolist() == [0.0, 4.0, 8.0]
    assert f["ctx_clear"].tolist() == [4.0, 8.0, 0.0]          # zeros after the last sound
    tab = {"llr_sub": np.zeros(2)}
    SoundCtx(p).augment(tab, None)
    assert all(np.isnan(tab[c]).all() and len(tab[c]) == 2 for c in SoundCtx.COLS)


@pytest.mark.model
def test_english_sound_score_model(tts, monkeypatch):
    import pronunciada

    text = "The quick brown fox jumps over the lazy dog"
    wav = tts(text)
    sc = pronunciada.Scorer("en", threads=4)
    assert sc.sound_score is not None and sc.sound_ctx is not None
    res = sc.score((wav, 16000), text)
    new = np.asarray(sc.details(res)["phone_score"], float)
    assert new.shape == (len(res._pronunciada["ref"].phones),) and np.all((new >= 0) & (new <= 2))
    monkeypatch.setenv("PRONUNCIADA_SOUND_SCORE", "0")
    old_sc = pronunciada.Scorer("en", threads=4)
    assert old_sc.sound_score is None
    old_res = old_sc.score((wav, 16000), text)
    old = np.asarray(old_sc.details(old_res)["phone_score"], float)
    assert not np.allclose(new, old)                            # the reported sound score changes ...
    assert [w.prob for w in res.words] == [w.prob for w in old_res.words]      # ... no probability does
    assert res.prob == old_res.prob
    # the 0-10 sentence scores read it too since sentence_r20; without it sentence_r19 answers
    assert old_sc.sentence_name == "sentence_r19" and res.scores != old_res.scores
    # the other languages do not load it
    assert pronunciada.Scorer("de", threads=2).sound_score is None


def test_word_inputs_from_the_sound_score():
    from pronunciada.scorer import _word_ctx

    blend = np.array([2.0, 1.0, 1.8, np.nan, 0.4])
    A = _word_ctx(blend, np.array([1.0, 0.6, 0.9, 0.5, 0.2]), np.array([0.9, 0.3, 0.8, 0.5, 0.1]), [0, 0, 1, 1, 2], 4)
    assert np.allclose(A[0], [1.5, 1.0, 0.3, 0.6, 0.5])
    assert np.allclose(A[1], [1.8, 1.8, 0.8, 0.9, 0.0])        # a sound without a score is left out
    assert np.allclose(A[2], [0.4, 0.4, 0.1, 0.2, 1.0])
    assert np.isnan(A[3]).all()                                 # a word without sounds
    from bench.calib.train_word_ctx import aggregate            # the training side computes the same thing

    assert np.allclose(aggregate(blend, [1.0, 0.6, 0.9, 0.5, 0.2], [0.9, 0.3, 0.8, 0.5, 0.1], [0, 0, 1, 1, 2], 4), A,
                       equal_nan=True)


@pytest.mark.model
def test_english_word_score_model_and_fallback(monkeypatch):
    import pronunciada

    sc = pronunciada.Scorer("en", threads=2)
    assert sc.word_score.meta.get("round") == 7 and "ss_mean" in sc.word_score.num
    assert pronunciada.Scorer("de", threads=2).word_score.meta.get("round") == 6
    monkeypatch.setenv("PRONUNCIADA_SOUND_SCORE", "0")
    assert pronunciada.Scorer("en", threads=2).word_score.meta.get("round") == 6


def test_utterance_inputs_from_the_sound_and_word_scores():
    from pronunciada.scorer import UTT_CTX, _utt_ctx

    u = _utt_ctx([2.0, 1.2, np.nan, 0.8], [1.0, 0.7, 0.5, 0.4], [0.9, 0.5, 0.5, 0.2], [9.0, 4.0, np.nan, 6.5])
    got = dict(zip(UTT_CTX, u))
    assert np.isclose(got["u_ss_mean"], (2.0 + 1.2 + 0.8) / 3) and got["u_ss_min"] == 0.8
    assert np.isclose(got["u_ss_below15"], 2 / 3) and np.isclose(got["u_ss_below10"], 1 / 3)
    assert got["u_pstr_min"] == 0.2 and got["u_plen_min"] == 0.4       # the sound without a score is left out
    assert np.isclose(got["u_w_mean"], 6.5) and got["u_w_min"] == 4.0
    assert np.isclose(got["u_w_below5"], 1 / 3) and np.isclose(got["u_w_below7"], 2 / 3)
    assert np.isnan(_utt_ctx([], [], [], [])).all()


@pytest.mark.model
def test_english_sentence_model_reads_them_and_falls_back(tts, monkeypatch):
    import pronunciada
    from pronunciada.scorer import UTT_CTX

    text = "The quick brown fox jumps over the lazy dog"
    wav = tts(text)
    sc = pronunciada.Scorer("en", threads=2)
    assert sc.sentence_name == "sentence_r20" and all(c in sc.sentence.num for c in UTT_CTX)
    S = sc.score((wav, 16000), text)._pronunciada["S"]
    assert all(np.isfinite(S[c]).all() for c in UTT_CTX)
    assert pronunciada.Scorer("de", threads=2).sentence_name == "sentence_r4"
    monkeypatch.setenv("PRONUNCIADA_SOUND_SCORE", "0")
    old = pronunciada.Scorer("en", threads=2)
    assert old.sentence_name == "sentence_r19"
    assert all(0 <= v <= 10 for v in old.score((wav, 16000), text).scores.values())
