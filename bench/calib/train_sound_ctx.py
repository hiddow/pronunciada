"""English 0-2 sound score with neighbour-context projections (sound_E2), speechocean762 TRAIN only.

    python -m bench.calib.train_sound_ctx cv        # 5 speaker folds, against the sound_E recipe
    python -m bench.calib.train_sound_ctx fit       # writes pronunciada/data/calib/sound_E2.npz + sound_E2_ctx.npz

Why: Pronunciada's 0-2 sound score follows the expert scores closely (Pearson) but ranked sounds
slightly worse than OpenPronounce (speechocean762 Spearman, L2-ARCTIC / EpaDB detection). Chosen on
speechocean762 train cross-validation only; no test set was looked at.

Recipe = the sound_E recipe (bench/calib/train_sound_emb.py: feature set B + native-prototype
inputs, same hyper-parameters and folds) with its single projection replaced by three projections
of the sound's pooled enc1 / enc3 / enc5 vector TOGETHER WITH its two neighbours' vectors (previous,
current, next; zeros at the edges of the utterance), fitted in-fold by ridge regression:
  ctx_proj    to the expert 0-2 score
  ctx_any     to "scored below 2"
  ctx_clear   to "scored below 1"
The reported score blends the model's three heads: (reg + BLEND * (P(lenient) + P(strict))) / (1 + BLEND).
Coaching and every probability do not read this model; the English 0-10 word and sentence scores read
summaries of it (bench/calib/train_word_ctx.py, bench/calib/train_sentence_ctx.py).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")

NAMES = ["ctx_proj", "ctx_any", "ctx_clear"]
PROTO = ["proto_cos", "proto_other", "proto_margin", "proto_has"]
ALPHA = 9e3                 # 3 x the sound_E ridge strength: three times as many inputs
BLEND = 0.5


def context(V, okV, utt, phone_index):
    """[previous | current | next] vectors per row; zeros where there is no neighbour or no vector."""
    key = {(u, int(k)): i for i, (u, k) in enumerate(zip(utt, phone_index))}

    def nb(d):
        out = np.zeros_like(V)
        for (u, k), i in key.items():
            j = key.get((u, k + d))
            if j is not None and okV[j]:
                out[i] = V[j]
        return out

    return np.concatenate([nb(-1), np.where(okV[:, None], V, 0), nb(+1)], axis=1)


def targets(y):
    return np.column_stack([y, (y < 2).astype(float), (y < 1).astype(float)])


def fit_projection(Vc, y, rows):
    from sklearn.linear_model import Ridge

    mu, sd = Vc[rows].mean(0), Vc[rows].std(0) + 1e-6
    m = Ridge(alpha=ALPHA).fit((Vc[rows] - mu) / sd, targets(y[rows]))
    return {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32), "W": m.coef_.T.astype(np.float32),
            "b": m.intercept_.astype(np.float32)}


def apply_projection(P, X):
    return ((X - P["mu"]) / P["sd"]) @ P["W"] + P["b"]


def projections(Vc, y, groups, tr, te, okV):
    """The three columns for rows te (fitted on the labelled rows of tr) and inner out-of-fold for tr."""
    from sklearn.model_selection import GroupKFold

    out = np.full((len(y), 3), np.nan)
    lab_tr = tr[np.isfinite(y[tr]) & okV[tr]]
    P = fit_projection(Vc, y, lab_tr)
    for rows in (te, tr):
        r = rows[okV[rows]]
        out[r] = apply_projection(P, Vc[r])
    for itr, ite in GroupKFold(5).split(lab_tr, None, groups[lab_tr]):
        out[lab_tr[ite]] = apply_projection(fit_projection(Vc, y, lab_tr[itr]), Vc[lab_tr[ite]])
    return out


def blend(reg, p_len, p_str):
    return (np.clip(reg, 0.0, 2.0) + BLEND * (p_len + np.minimum(p_str, p_len))) / (1.0 + BLEND)


def _metrics(v, y):
    from scipy.stats import spearmanr

    from bench.metrics import pearson, roc_auc

    m = np.isfinite(y) & np.isfinite(v)
    return {"pearson": float(pearson(v[m], y[m])), "spearman": float(spearmanr(v[m], y[m]).statistic),
            "rmse": float(np.sqrt(np.mean((v[m] - y[m]) ** 2))),
            "auc_lt2": float(roc_auc((y[m] < 2).astype(int), -v[m])), "auc_lt1": float(roc_auc((y[m] < 1).astype(int), -v[m]))}


def _load():
    from bench.calib import train_sound_emb as TS

    df, t, lab, groups, vocab, V = TS.load()
    okV = np.isfinite(V[:, 0])
    return df, t, lab, groups, vocab, okV, context(V, okV, df.utt.values, df.phone_index.values.astype(int))


def cv():
    from bench.calib import train_sound_emb as TS
    from bench.calib.common import save_json, speaker_folds
    from bench.calib.fitlib import calibrate_oof, cv_heads
    from bench.calib.train_sound import KINDS
    from pronunciada import features as F

    df, t, lab, groups, vocab, okV, Vc = _load()
    V = Vc[:, 1024:2048]
    spec = F.SOUND_SETS[TS.SPEC]
    from bench.calib.common import load_json

    params = load_json("calib_sound.json")["params"]
    y = lab["reg"]
    folds = speaker_folds(groups)
    res, keep = {}, {}
    for name in ("E", "E2"):
        num = list(spec["num"]) + (TS.EXTRA if name == "E" else PROTO + NAMES)
        cm = F.categorical_mask(num, spec["cat"], vocab)
        oof = {h: np.full(len(df), np.nan) for h in ("reg", "len", "str")}
        for tr, te in folds:                       # projections are fitted inside each fold
            tt = dict(t)
            if name == "E":
                tt["emb_proj"] = TS.projection_for(np.where(okV[:, None], V, np.nan), y, groups, tr, te, okV)
            else:
                Z = projections(Vc, y, groups, tr, te, okV)
                for j, n in enumerate(NAMES):
                    tt[n] = Z[:, j]
            X = F.matrix(tt, num, spec["cat"], vocab)
            o, _ = cv_heads(X, lab, KINDS, groups, params, cm, folds=[(tr, te)])
            for h in oof:
                oof[h][te] = o[h][te]
        _, _, pcv = calibrate_oof(oof, lab, KINDS, groups)
        keep[name] = (oof["reg"], blend(oof["reg"], pcv["len"], pcv["str"]))
        res[name] = {"reg": _metrics(oof["reg"], y), "blend": _metrics(keep[name][1], y)}
        print(name, json.dumps(res[name]), flush=True)
    # paired speaker bootstrap: the new reported score (E2 blend) against today's (E reg)
    from scipy.stats import spearmanr

    from bench.metrics import roc_auc

    a, b = keep["E"][0], keep["E2"][1]
    m = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    uniq, inv = np.unique(groups[m], return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(0)
    ya, aa, bb = y[m], a[m], b[m]
    D = []
    for _ in range(1000):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        D.append([spearmanr(bb[i], ya[i]).statistic - spearmanr(aa[i], ya[i]).statistic,
                  roc_auc((ya[i] < 2).astype(int), -bb[i]) - roc_auc((ya[i] < 2).astype(int), -aa[i])])
    D = np.array(D)
    res["delta_E2blend_minus_Ereg"] = {n: {"value": float(D[:, j].mean()), "lo": float(np.quantile(D[:, j], 0.025)),
                                           "hi": float(np.quantile(D[:, j], 0.975))} for j, n in enumerate(("spearman", "auc_lt2"))}
    print(json.dumps(res["delta_E2blend_minus_Ereg"]), flush=True)
    save_json("calib_sound_ctx.json", res)


def fit_final():
    from sklearn.model_selection import GroupKFold

    from bench.calib import train_sound_emb as TS
    from bench.calib.common import load_json, save_json, ship_dir
    from bench.calib.fitlib import calibrate_oof, cv_heads, fit_final as ff
    from bench.calib.train_sound import KINDS
    from pronunciada import features as F
    from pronunciada.calibrate import save_level

    df, t, lab, groups, vocab, okV, Vc = _load()
    y = lab["reg"]
    spec = F.SOUND_SETS[TS.SPEC]
    num = list(spec["num"]) + PROTO + NAMES
    params = load_json("calib_sound.json")["params"]
    # training rows: inner out-of-fold projections; runtime: the projection fitted on all labelled rows
    lab_rows = np.arange(len(df))[np.isfinite(y) & okV]
    Pall = fit_projection(Vc, y, lab_rows)
    Z = np.full((len(df), 3), np.nan)
    Z[okV] = apply_projection(Pall, Vc[okV])
    for itr, ite in GroupKFold(5).split(lab_rows, None, groups[lab_rows]):
        Z[lab_rows[ite]] = apply_projection(fit_projection(Vc, y, lab_rows[itr]), Vc[lab_rows[ite]])
    tt = dict(t)
    for j, n in enumerate(NAMES):
        tt[n] = Z[:, j]
    X = F.matrix(tt, num, spec["cat"], vocab)
    cm = F.categorical_mask(num, spec["cat"], vocab)
    oof, _ = cv_heads(X, lab, KINDS, groups, params, cm)
    cal, _, _ = calibrate_oof(oof, lab, KINDS, groups)
    heads, parity = ff(X, lab, KINDS, params, cm, clips={"reg": (0.0, 2.0)})
    for h in ("len", "str"):
        heads[h]["calib"] = cal[h]
    dest = ship_dir() / "sound_E2.npz"
    save_level(dest, num, spec["cat"], {c: vocab[c] for c in spec["cat"]},
               {h: {k: v for k, v in hh.items() if k != "_model"} for h, hh in heads.items()},
               {"level": "sound", "set": "B+ctx", "trained_on": "speechocean762 train",
                "thresholds": {"len": 1.0, "str": 1.8}, "blend": BLEND,
                "extra": "neighbour-context projections of the per-sound ZIPA enc1/enc3/enc5 vectors "
                         "(sound_E2_ctx.npz, pronunciada/sound_emb.py SoundCtx) + the sound_E native prototypes"})
    np.savez_compressed(ship_dir() / "sound_E2_ctx.npz", mu=Pall["mu"], sd=Pall["sd"],
                        W=Pall["W"].astype(np.float16), b=Pall["b"])
    out = {"walker_parity": parity, "kb": {p.name: round(p.stat().st_size / 1024, 1)
                                           for p in (dest, ship_dir() / "sound_E2_ctx.npz")}}
    save_json("calib_sound_ctx_fit.json", out)
    print(json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cv", "fit"])
    a = ap.parse_args()
    cv() if a.step == "cv" else fit_final()


if __name__ == "__main__":
    main()
