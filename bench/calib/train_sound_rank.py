"""English: a rank-order head for the reported 0-2 sound score (sound_E2_rank), speechocean762 TRAIN only.

    python -m bench.calib.train_sound_rank cv       # 5 speaker folds: the head, and the weight it gets in the reported score
    python -m bench.calib.train_sound_rank fit      # pronunciada/data/calib/sound_E2_rank.npz

Why: the reported sound score follows the experts' scores closely (Pearson) but ranked sounds worse than
OpenPronounce's distilled model on the speechocean762 test set (Spearman 0.477 against 0.496, the one
significant loss left on the learner benchmark of 28 November 2026). Four sounds in five are scored
exactly 2 by the experts, so rank order is decided by one question: is this sound below 2? The sound_E2
heads answer other questions (the mean score; at least 1.0; at least 1.8).

Recipe: one more head on the sound_E2 inputs (same features, same in-fold projections) for "the experts'
score is below 2", and the reported score becomes (blend + WEIGHT * 2 * (1 - P(below 2))) / (1 + WEIGHT),
where blend is today's reported score. Chosen on speechocean762 train cross-validation only; no test set
was looked at. The head's setting is the best of four by cross-validated Spearman. WEIGHT: the grid value
with the highest cross-validated Spearman among those that keep the cross-validated Pearson within
MAX_PEARSON_DROP of today's.

The English word and sentence scores keep reading today's blend (they were trained on it); coaching
and every probability read neither.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

NAME = "sound_E2_rank"
GRID = {"A": dict(learning_rate=0.1, max_iter=200, max_leaf_nodes=31, min_samples_leaf=40),
        "B": dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40),
        "C": dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=80),
        "D": dict(learning_rate=0.03, max_iter=600, max_leaf_nodes=63, min_samples_leaf=100)}
WEIGHTS = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
MAX_PEARSON_DROP = 0.015


def mix(blend, p_below2, w):
    return (blend + w * 2.0 * (1.0 - p_below2)) / (1.0 + w)


def _setup():
    from bench.calib import train_sound_ctx as SC
    from bench.calib import train_sound_emb as TS
    from pronunciada import features as F

    df, t, lab, groups, vocab, okV, Vc = SC._load()  # noqa: SLF001
    spec = F.SOUND_SETS[TS.SPEC]
    num = list(spec["num"]) + SC.PROTO + SC.NAMES
    return df, t, lab["reg"], groups, vocab, okV, Vc, spec, num, F.categorical_mask(num, spec["cat"], vocab)


def _metrics(v, y):
    from scipy.stats import spearmanr

    from bench.metrics import pearson, roc_auc

    m = np.isfinite(y) & np.isfinite(v)
    return {"pearson": float(pearson(v[m], y[m])), "spearman": float(spearmanr(v[m], y[m]).statistic),
            "auc_lt2": float(roc_auc((y[m] < 2).astype(int), -v[m])), "auc_lt1": float(roc_auc((y[m] < 1).astype(int), -v[m]))}


def cv():
    from scipy.stats import spearmanr

    from bench.calib import train_sound_ctx as SC
    from bench.calib import train_word_ctx as WC
    from bench.calib.common import calib_cache, fit, fit_calib, raw, save_json, speaker_folds
    from bench.calib.common import apply_calib
    from pronunciada import features as F
    import pickle

    df, t, y, groups, vocab, okV, Vc, spec, num, cm = _setup()
    blend = WC.sound_oof()["blend"]                      # today's reported score, out of fold (same folds)
    ok = np.isfinite(y)
    n = len(y)
    Z = {k: np.full(n, np.nan) for k in GRID}
    folds = speaker_folds(groups)
    for tr, te in folds:
        tt = dict(t)
        P = SC.projections(Vc, y, groups, tr, te, okV)
        for j, nm in enumerate(SC.NAMES):
            tt[nm] = P[:, j]
        X = F.matrix(tt, num, spec["cat"], vocab)
        tr = tr[ok[tr]]
        for k, p in GRID.items():
            Z[k][te] = raw(fit("prob", p, X[tr], (y[tr] < 2).astype(float), cm), X[te])
    res = {"today": _metrics(blend, y), "head": {k: _metrics(-Z[k], y) for k in GRID}}
    best = max(GRID, key=lambda k: res["head"][k]["spearman"])
    z = Z[best]
    p2 = np.full(n, np.nan)
    for tr, te in folds:                                  # Platt map fitted in fold
        tr = tr[ok[tr]]
        p2[te] = apply_calib(fit_calib(z[tr], (y[tr] < 2).astype(int), "platt"), z[te])
    res["best"] = best
    res["mix"] = {str(w): _metrics(mix(blend, p2, w), y) for w in WEIGHTS}
    okw = [w for w in WEIGHTS if res["mix"][str(w)]["pearson"] >= res["today"]["pearson"] - MAX_PEARSON_DROP]
    res["weight"] = max(okw, key=lambda w: res["mix"][str(w)]["spearman"])
    new = mix(blend, p2, res["weight"])
    m = ok & np.isfinite(new) & np.isfinite(blend)
    us, inv = np.unique(groups[m], return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(us))]
    rng = np.random.default_rng(0)
    yy, a, b = y[m], blend[m], new[m]
    D = []
    for _ in range(1000):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        D.append(spearmanr(b[i], yy[i]).statistic - spearmanr(a[i], yy[i]).statistic)
    res["delta_spearman"] = {"value": float(np.mean(D)), "lo": float(np.quantile(D, 0.025)), "hi": float(np.quantile(D, 0.975))}
    (calib_cache() / "sound_rank_oof.pkl").write_bytes(pickle.dumps({"z": z, "p2": p2}))
    print(json.dumps(res, indent=1), flush=True)
    save_json("calib_sound_rank.json", res)


def fit_final():
    import pickle

    from sklearn.model_selection import GroupKFold

    from bench.calib import train_sound_ctx as SC
    from bench.calib.common import calib_cache, export_trees, fit, fit_calib, load_json, save_json, ship_dir, walker_parity
    from pronunciada import features as F
    from pronunciada.calibrate import save_level

    res = load_json("calib_sound_rank.json")
    assert res and "weight" in res, "run cv first"
    df, t, y, groups, vocab, okV, Vc, spec, num, cm = _setup()
    ok = np.isfinite(y)
    # as sound_E2: training rows read inner out-of-fold projections, the runtime the projection fitted on all rows
    lab_rows = np.arange(len(df))[ok & okV]
    Pall = SC.fit_projection(Vc, y, lab_rows)
    shipped = np.load(ship_dir() / "sound_E2_ctx.npz")
    assert np.allclose(shipped["mu"], Pall["mu"], atol=1e-4), "the shipped sound_E2 projection is not reproduced"
    Zp = np.full((len(df), 3), np.nan)
    Zp[okV] = SC.apply_projection(Pall, Vc[okV])
    for itr, ite in GroupKFold(5).split(lab_rows, None, groups[lab_rows]):
        Zp[lab_rows[ite]] = SC.apply_projection(SC.fit_projection(Vc, y, lab_rows[itr]), Vc[lab_rows[ite]])
    tt = dict(t)
    for j, nm in enumerate(SC.NAMES):
        tt[nm] = Zp[:, j]
    X = F.matrix(tt, num, spec["cat"], vocab)
    rows = np.flatnonzero(ok)
    m = fit("prob", GRID[res["best"]], X[rows], (y[rows] < 2).astype(float), cm)
    z = pickle.loads((calib_cache() / "sound_rank_oof.pkl").read_bytes())["z"]
    cal = fit_calib(z[ok], (y[ok] < 2).astype(int), "platt")       # on the out-of-fold log-odds
    dest = ship_dir() / f"{NAME}.npz"
    save_level(dest, num, spec["cat"], {c: vocab[c] for c in spec["cat"]},
               {"lt2": {"kind": "prob", "trees": export_trees(m, X.shape[1]), "calib": cal}},
               {"level": "sound", "set": "B+ctx", "trained_on": "speechocean762 train", "target": "expert score below 2",
                "weight": res["weight"], "params": res["best"], "reads": "the sound_E2 inputs (sound_E2_ctx.npz projections)"})
    out = {"walker_parity": walker_parity(m, X[rows[:20000]]), "kb": round(dest.stat().st_size / 1024, 1)}
    res["fit"] = out
    save_json("calib_sound_rank.json", res)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cv", "fit"])
    {"cv": cv, "fit": fit_final}[ap.parse_args().step]()
