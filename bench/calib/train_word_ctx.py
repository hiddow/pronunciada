"""English 0-10 word score that also reads the sound-score model (word_reg_r7), speechocean762 TRAIN only.

    python -m bench.calib.train_word_ctx cv         # 5 speaker folds x 3 seeds against the word_reg_r6 recipe
    python -m bench.calib.train_word_ctx fit        # writes pronunciada/data/calib/word_reg_r7.npz

Recipe = the round-6 word regression (bench/calib/train_word_emb.py variant "word": WORD_NUM on the
universal sound model + a projection of the word-pooled ZIPA stack-1 activations) plus five inputs
aggregated over the word's sounds from the English sound-score model sound_E2
(bench/calib/train_sound_ctx.py), taken OUT OF FOLD for training:
  ss_mean, ss_min      mean / lowest blended 0-2 sound score of the word's sounds
  ss_pstr_min          lowest P(strict) of its sounds
  ss_plen_min          lowest P(lenient)
  ss_share_below       share of its sounds with a blended score below 1.5
Chosen on speechocean762 train cross-validation only; no test set was looked at. Only the reported
0-10 English word score reads it (0.6 x this + 0.4 x the sequence head, as before); word acceptance
probabilities, coaching and the sentence inputs are unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")

NAMES = ["ss_mean", "ss_min", "ss_pstr_min", "ss_plen_min", "ss_share_below"]
BELOW = 1.5


def aggregate(blend, p_len, p_str, word_of_sound, n_words: int) -> np.ndarray:
    """[n_words, 5] from per-sound values; word_of_sound = word index of every sound (0 .. n_words-1).
    The runtime (pronunciada.scorer) calls this same function."""
    out = np.full((n_words, len(NAMES)), np.nan)
    w = np.asarray(word_of_sound, np.int64)
    b, pl, ps = (np.asarray(x, np.float64) for x in (blend, p_len, p_str))
    for k in range(n_words):
        m = (w == k) & np.isfinite(b)
        if m.any():
            out[k] = (b[m].mean(), b[m].min(), ps[m].min(), pl[m].min(), float(np.mean(b[m] < BELOW)))
    return out


def sound_oof() -> dict:
    """Out-of-fold outputs of the sound_E2 recipe on every train sound (cached)."""
    from bench.calib import train_sound_ctx as SC
    from bench.calib import train_sound_emb as TS
    from bench.calib.common import calib_cache, load_json, speaker_folds
    from bench.calib.fitlib import calibrate_oof, cv_heads
    from bench.calib.train_sound import KINDS
    from pronunciada import features as F

    p = calib_cache() / "sound_ctx_oof.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    df, t, lab, groups, vocab, okV, Vc = SC._load()
    spec = F.SOUND_SETS[TS.SPEC]
    params = load_json("calib_sound.json")["params"]
    y = lab["reg"]
    num = list(spec["num"]) + SC.PROTO + SC.NAMES
    cm = F.categorical_mask(num, spec["cat"], vocab)
    oof = {h: np.full(len(df), np.nan) for h in ("reg", "len", "str")}
    for tr, te in speaker_folds(groups):
        tt = dict(t)
        Z = SC.projections(Vc, y, groups, tr, te, okV)
        for j, n in enumerate(SC.NAMES):
            tt[n] = Z[:, j]
        X = F.matrix(tt, num, spec["cat"], vocab)
        o, _ = cv_heads(X, lab, KINDS, groups, params, cm, folds=[(tr, te)])
        for h in oof:
            oof[h][te] = o[h][te]
    _, _, pcv = calibrate_oof(oof, lab, KINDS, groups)
    S = {"utt": df.utt.values.astype(str), "wi": df.word_index.values.astype(int),
         "blend": SC.blend(oof["reg"], pcv["len"], pcv["str"]), "reg": np.clip(oof["reg"], 0, 2),
         "plen": pcv["len"], "pstr": np.minimum(pcv["str"], pcv["len"])}
    p.write_bytes(pickle.dumps(S))
    return S


def load():
    from bench.calib import train_word_emb as TW

    d = TW.load()
    S = sound_oof()
    rows = {}
    for i, (u, w) in enumerate(zip(S["utt"], S["wi"])):
        rows.setdefault((u, int(w)), []).append(i)
    new = np.full((len(d["y"]), len(NAMES)), np.nan)
    for j, (u, w) in enumerate(zip(d["utt"], d["word_index"])):
        ix = rows.get((u, int(w)))
        if ix:
            new[j] = aggregate(S["blend"][ix], S["plen"][ix], S["pstr"][ix], np.zeros(len(ix), int), 1)[0]
    d["new"] = new
    return d


def _cv(d, X, seed):
    from bench.calib import train_word_emb as TW
    from bench.calib.common import fit, raw
    from bench.calib.train_delivery import seeded_folds

    y, spk = d["y"], d["spk"]
    oof = np.zeros(len(y))
    for tr, te in seeded_folds(spk, seed):
        _, ptr, p = TW._proj_fit(d["E"][tr], y[tr], spk[tr], seed + 100)
        Xtr, Xte = np.column_stack([X[tr], ptr]), np.column_stack([X[te], TW._proj_apply(p, d["E"][te])])
        oof[te] = np.clip(raw(fit("reg", TW.PARAMS, Xtr, y[tr], [False] * Xtr.shape[1]), Xte), 0, 10)
    return oof


def cv():
    from scipy.stats import spearmanr

    from bench.calib.common import save_json
    from bench.calib.train_delivery import SEEDS

    d = load()
    y, spk = d["y"], d["spk"]
    res, O = {}, {}
    for name, X in (("r6", d["X"]), ("r7", np.column_stack([d["X"], d["new"]]))):
        O[name] = [_cv(d, X, s) for s in SEEDS]
        res[name] = {"pearson": float(np.mean([np.corrcoef(o, y)[0, 1] for o in O[name]])),
                     "spearman": float(np.mean([spearmanr(o, y).statistic for o in O[name]]))}
        print(name, json.dumps(res[name]), flush=True)
    a, b = np.mean(O["r6"], 0), np.mean(O["r7"], 0)
    us = np.unique(spk)
    idx = {s: np.flatnonzero(spk == s) for s in us}
    rng = np.random.default_rng(0)
    D = []
    for _ in range(1000):
        i = np.concatenate([idx[s] for s in rng.choice(us, len(us))])
        D.append([np.corrcoef(b[i], y[i])[0, 1] - np.corrcoef(a[i], y[i])[0, 1],
                  spearmanr(b[i], y[i]).statistic - spearmanr(a[i], y[i]).statistic])
    D = np.array(D)
    res["delta"] = {n: {"value": float(D[:, j].mean()), "lo": float(np.quantile(D[:, j], 0.025)),
                        "hi": float(np.quantile(D[:, j], 0.975))} for j, n in enumerate(("pearson", "spearman"))}
    print(json.dumps(res["delta"]), flush=True)
    save_json("calib_word_ctx.json", res)


def fit_ship():
    from bench.calib import train_word_emb as TW
    from bench.calib.common import export_trees, fit, save_json, ship_dir, walker_parity
    from pronunciada import features as F
    from pronunciada.calibrate import save_level

    d = load()
    X, y, spk = np.column_stack([d["X"], d["new"]]), d["y"], d["spk"]
    alpha, P, proj = TW._proj_fit(d["E"], y, spk, seed=0)      # trees see 5-fold OOF projections
    Xf = np.column_stack([X, P])
    m = fit("reg", TW.PARAMS, Xf, y, [False] * Xf.shape[1])
    dest = ship_dir() / "word_reg_r7.npz"
    num = list(F.WORD_NUM) + NAMES + ["emb_word"]
    save_level(dest, num, [], {}, {"reg": {"kind": "reg", "trees": export_trees(m, Xf.shape[1]), "clip": (0.0, 10.0)}},
               {"level": "word_reg", "round": 7, "trained_on": "speechocean762 train", "needs": "sound_E2",
                "projection": {"names": ["emb_word"], "layers": ["enc1"], "alpha": alpha}})
    z = dict(np.load(dest, allow_pickle=False))
    for k in ("mu", "sd", "W", "b"):
        z[f"proj/{k}"] = np.asarray(proj[k], dtype=np.float32 if k == "W" else np.float64)
    np.savez_compressed(dest, **z)
    out = {"alpha": alpha, "walker_parity_max_abs": walker_parity(m, Xf), "kb": round(dest.stat().st_size / 1024, 1)}
    save_json("calib_word_ctx_fit.json", out)
    print(json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cv", "fit"])
    a = ap.parse_args()
    cv() if a.step == "cv" else fit_ship()


if __name__ == "__main__":
    main()
