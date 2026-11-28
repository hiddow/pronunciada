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
    assert [w.prob for w in res.words] == [w.prob for w in old_res.words]      # ... nothing else does
    assert res.prob == old_res.prob and res.scores == old_res.scores
    # the other languages do not load it
    assert pronunciada.Scorer("de", threads=2).sound_score is None
