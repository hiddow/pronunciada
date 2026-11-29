"""Mandarin: one score per character (syllable), `SyllableResult.prob`.

The word probability answers "was this the right word?" and is calibrated on native speech with
planted changes. A learner's teacher marks single characters, and most of the marks are tones. This
model reads the evidence of one syllable (its tone posteriors, its sounds' probabilities and
likelihood ratios, the tones around it) plus its word's sound evidence, and returns the probability
that a teacher would mark the character wrong. It is fitted on the OMPAL dev learners' teacher marks
(bench/calib/train_char_score.py); `SyllableResult.prob` = 1 - that probability.

It does not move with strictness (its inputs are read at strictness 0.5) and it does not change any
other output. Config key "char_score"; PRONUNCIADA_CHAR_SCORE=0 turns it off.
"""
from __future__ import annotations

import os

import numpy as np

TONE = (["t_logit"] + [f"t_lp{k}" for k in range(1, 6)] + [f"t_exp{k}" for k in range(6)]
        + [f"t_prev{k}" for k in range(6)] + [f"t_next{k}" for k in range(6)] + ["log_frames", "pos", "last", "first"])
SOUND = ["ph_min", "on_min", "nu_min", "co_min", "ph_mean", "llr_min", "llr_mean", "z_min", "z_mean", "pk_min",
         "pk_mean", "on_llr", "nu_llr", "co_llr", "on_z", "nu_z", "n_ph", "has_on", "has_co"]
WORD = ["w_sounds", "w_present", "w_contrast", "w_nsyl"]
NUM = TONE + SOUND + WORD


def _lg(p):
    p = np.asarray(p, np.float64)
    return np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


def _mn(x):
    return float(np.min(x)) if len(x) else np.nan


def _me(x):
    return float(np.mean(x)) if len(x) else np.nan


def _tone(t) -> int:
    return int(min(max(int(t), 0), 5)) if t is not None else 0


def features(ref, ev, tab: dict, phone_prob, prosody: list[dict], words: list[tuple]) -> np.ndarray:
    """[n syllables, len(NUM)]; a row of NaN for a syllable without a scored tone.

    phone_prob: per-sound probability at strictness 0.5. words: per reference word
    (sounds probability, present probability or None, contrast factor or None) at strictness 0.5."""
    n = len(ref.syllables)
    X = np.full((n, len(NUM)), np.nan)
    word_of = np.zeros(n, int)
    for wi, w in enumerate(ref.words):
        word_of[w.syllables[0]:w.syllables[1]] = wi
    p, llr, z, pk = (np.asarray(v, np.float64) for v in (phone_prob, tab["llr_sub"], tab["z_llr_sub"], tab["peak_post"]))
    for si, sy in enumerate(ref.syllables):
        d = prosody[si] if si < len(prosody) else {}
        if sy.tone is None or d.get("tone_probs") is None or d.get("tone_prob") is None:
            continue
        a, b = sy.phones
        exp = np.zeros(6)
        exp[_tone(sy.tone)] = 1
        prv, nxt = np.zeros(6), np.zeros(6)
        prv[_tone(ref.syllables[si - 1].tone) if si > 0 else 0] = 1
        nxt[_tone(ref.syllables[si + 1].tone) if si + 1 < n else 0] = 1
        frames = max(int(ev.slots[b - 1].end_frame) - int(ev.slots[a].start_frame), 1) if b > a else 1
        tone = np.concatenate([[_lg(d["tone_prob"])], _lg(d["tone_probs"]), exp, prv, nxt,
                               [np.log1p(frames), si / max(n - 1, 1), float(si == n - 1), float(si == 0)]])
        idx = list(range(a, b))
        nuc = [i for i in idx if ref.phones[i].is_nucleus]
        on = [i for i in idx if i < nuc[0]] if nuc else idx
        co = [i for i in idx if i > nuc[-1]] if nuc else []
        snd = [float(_lg(_mn(p[idx]))), float(_lg(_mn(p[on]))), float(_lg(_mn(p[nuc]))), float(_lg(_mn(p[co]))),
               _me(_lg(p[idx])) if idx else np.nan, _mn(llr[idx]), _me(llr[idx]), _mn(z[idx]), _me(z[idx]), _mn(pk[idx]),
               _me(pk[idx]), _mn(llr[on]), _mn(llr[nuc]), _mn(llr[co]), _mn(z[on]), _mn(z[nuc]), float(len(idx)),
               float(len(on) > 0), float(len(co) > 0)]
        wi = int(word_of[si])
        ws, wp, wc = words[wi]
        w = ref.words[wi]
        wrd = [float(_lg(ws)), float(_lg(1.0 if wp is None else wp)), float(_lg(1.0 if wc is None else wc)),
               float(w.syllables[1] - w.syllables[0])]
        X[si] = np.concatenate([tone, snd, wrd])
    return X


class CharScore:
    def __init__(self, name: str, calib_dir: str | None = None):
        from . import calibrate as C

        self.model = C.load_level(name, calib_dir)
        assert self.model.num == NUM, "char_score: the model's inputs do not match this code"
        self.name = name

    def error_prob(self, X: np.ndarray) -> list[float | None]:
        """P(a teacher marks the character wrong) per syllable; None where it is not scored."""
        ok = np.isfinite(X[:, 0])
        out: list[float | None] = [None] * len(X)
        if ok.any():
            p = self.model.heads["err"].predict(X[ok])
            for i, v in zip(np.flatnonzero(ok), p):
                out[int(i)] = float(v)
        return out


def load(lang: str, cfg: dict, calib_dir: str | None = None) -> CharScore | None:
    name = cfg.get("char_score", {}).get(lang)
    if not name or os.environ.get("PRONUNCIADA_CHAR_SCORE", "1") == "0":
        return None
    return CharScore(name, calib_dir)
