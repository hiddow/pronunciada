"""English sentence trees that also read the sound-score and word-score models (sentence_r20),
speechocean762 TRAIN only.

    python -m bench.calib.train_sentence_ctx cv      # 5 speaker folds x 3 seeds against the sentence_r19 recipe
    python -m bench.calib.train_sentence_ctx fit     # native check, then pronunciada/data/calib/sentence_r20.npz

Recipe = the round-19 sentence trees (bench/round19/fit_final.py, config CAND: the round-2 inputs, every
delivery group, the F0 summary and the projection of the std-pooled activations of every encoder stack)
plus 14 inputs per utterance summarising the English sound-score model sound_E2 and the word-score model
word_reg_r7 (pronunciada.scorer._utt_ctx), taken OUT OF FOLD for training. Chosen on speechocean762
train cross-validation only; no test set was looked at. The sequence head and its weight are unchanged.

Native check (as in round 19): on the seeded FLEURS-validation English clips the median fluency,
prosodic and total of the new trees may not be more than 0.3 below the sentence_r19 trees'.
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np

CAND = "deliv:all,f0,proj:enc0.std+enc1.std+enc2.std+enc3.std+enc4.std+enc5.std+final.std"
MAX_DROP = 0.3


def extra(ids) -> np.ndarray:
    """[n, 14] out-of-fold inputs for the train utterances `ids` (cached)."""
    from bench.calib import train_word_ctx as WC
    from bench.calib.common import calib_cache
    from bench.calib.train_delivery import SEEDS
    from pronunciada.scorer import UTT_CTX, _utt_ctx

    p = calib_cache() / "sentence_ctx_extra.pkl"
    if p.exists():
        z = pickle.loads(p.read_bytes())
    else:
        so = WC.sound_oof()
        W = WC.load()
        wo = WC._cv(W, np.column_stack([W["X"], W["new"]]), SEEDS[0])  # noqa: SLF001
        by_s, by_w = {}, {}
        for i, u in enumerate(so["utt"]):
            by_s.setdefault(str(u), []).append(i)
        for i, u in enumerate(W["utt"]):
            by_w.setdefault(str(u), []).append(i)
        z = {}
        for u in sorted(set(by_s) | set(by_w)):
            a, b = np.array(by_s.get(u, []), int), np.array(by_w.get(u, []), int)
            z[u] = _utt_ctx(so["blend"][a], so["plen"][a], so["pstr"][a], wo[b])
        p.write_bytes(pickle.dumps(z))
    E = np.array([z.get(i, np.full(len(UTT_CTX), np.nan)) for i in ids])
    assert np.isfinite(E[:, 0]).mean() > 0.99 and np.isfinite(E[:, 9]).mean() > 0.99
    return E


def cv():
    from bench.calib.common import save_json
    from bench.round19 import data as RD
    from bench.round19 import exp_utt as EU

    d = EU.load_train()
    E = extra(d["ids"])
    Y, spk = d["Y"], d["spk"]
    res, O = {}, {}
    for name, cfg in (("r19", CAND), ("r20", CAND + ",worst")):
        if name == "r20":
            d["worst"] = E                       # exp_utt's slot for extra per-utterance inputs
        per = [EU.cv(d, cfg, s, return_oof=True) for s in RD.SEEDS]
        res[name] = {k: float(np.mean([p[0][k] for p in per])) for k in per[0][0]}
        O[name] = np.mean([p[1] for p in per], 0)
        print(name, json.dumps(res[name]), flush=True)
    us = np.unique(spk)
    idx = {s: np.flatnonzero(spk == s) for s in us}
    rng = np.random.default_rng(0)
    D = []
    for _ in range(1000):
        i = np.concatenate([idx[s] for s in rng.choice(us, len(us))])
        D.append([np.corrcoef(O["r20"][i, j], Y[i, j])[0, 1] - np.corrcoef(O["r19"][i, j], Y[i, j])[0, 1] for j in range(4)])
    D = np.array(D)
    res["delta"] = {h: {"value": float(D[:, j].mean()), "lo": float(np.quantile(D[:, j], 0.025)),
                        "hi": float(np.quantile(D[:, j], 0.975))} for j, h in enumerate(RD.HEADS)}
    print(json.dumps(res["delta"]), flush=True)
    save_json("calib_sentence_ctx.json", res)


def fit_all(with_extra: bool, seed: int = 0) -> dict:
    from bench.calib import train_delivery as TD
    from bench.calib.common import SMALL_GRID, fit
    from bench.round19 import data as RD
    from bench.round19 import exp_utt as EU
    from bench.round19 import fit_final as FF
    from pronunciada import delivery as DV
    from pronunciada import features as F
    from pronunciada.scorer import UTT_CTX

    d = EU.load_train()
    cols, layers, _ = FF.columns(CAND)
    U_cols = cols[len(F.SENT_NUM):]
    src = {**{c: d["deliv"][c] for c in DV.ALL}, **dict(zip(FF.F0_COLS, d["f0"].T))}
    X = np.column_stack([d["XB"]] + [src[c] for c in U_cols])
    if with_extra:
        X = np.column_stack([X, extra(d["ids"])])
        cols = cols + list(UTT_CTX)
    Y, spk = d["Y"], d["spk"]
    E = np.column_stack([RD.pooled_part(d["emb"][RD.layer_of(k)], k) for k in layers])
    alpha, P, _ = TD.pick_alpha(E, Y, spk, seed=seed)
    path, mu, sdv = TD.ridge_path(E, Y, [alpha])
    proj = {"alpha": alpha, "mu": mu, "sd": sdv, "W": path[0][0], "b": path[0][1], "layers": list(layers)}
    X = np.column_stack([X, P])
    cols = cols + FF.PROJ_NAMES
    models = [fit("reg", SMALL_GRID["s2"], X, Y[:, j], [False] * X.shape[1], None) for j in range(len(RD.HEADS))]
    return {"cfg": CAND + (",utt_ctx" if with_extra else ""), "cols": cols, "proj": proj, "models": models, "X": X}


def native_check(new: dict, old: dict) -> dict:
    from bench.data.common import cache_root
    from bench.round19 import data as RD
    from bench.round19 import fit_final as FF

    d = cache_root() / "round19" / "english" / "feats" / "fleurs_validation_fp32"
    utts = [v for p in sorted(d.glob("shard*.pkl")) for v in pickle.loads(p.read_bytes()).values() if "error" not in v]
    assert utts and all("u_ss_mean" in u["S"] for u in utts), "re-extract FLEURS validation with the current scorer"
    a, b = FF.predict(new, utts), FF.predict(old, utts)
    out = {"n": len(utts)}
    for j, h in enumerate(RD.HEADS):
        out[h] = {"median_r19": float(np.median(b[:, j])), "median_r20": float(np.median(a[:, j])),
                  "median_delta": float(np.median(a[:, j]) - np.median(b[:, j]))}
    out["pass"] = bool(all(out[h]["median_delta"] >= -MAX_DROP for h in ("fluency", "prosodic", "total")))
    return out


def fit_ship():
    from bench.calib.common import save_json, ship_dir
    from bench.round19 import fit_final as FF

    new, old = fit_all(True), fit_all(False)
    g = native_check(new, old)
    print(json.dumps(g), flush=True)
    if not g["pass"]:
        raise SystemExit("native check failed: nothing written")
    dest, parity = FF.export(new, "sentence_r20")
    z = dict(np.load(dest, allow_pickle=False))
    meta = json.loads(bytes(z["meta"]).decode("utf-8"))
    meta.update(round=20, needs="sound_E2 + word_reg_r7", fallback="sentence_r19",
                reg_trained_on="speechocean762 train (bench/calib/train_sentence_ctx.py)")
    z["meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(dest, **z)
    out = {"native_check": g, "walker_parity_max_abs": parity, "kb": round(dest.stat().st_size / 1024, 1),
           "columns": new["cols"], "projection_alpha": new["proj"]["alpha"]}
    save_json("calib_sentence_ctx_fit.json", out)
    print("wrote", ship_dir() / "sentence_r20.npz", out["kb"], "kB; walker parity", parity, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cv", "fit"])
    a = ap.parse_args()
    cv() if a.step == "cv" else fit_ship()


if __name__ == "__main__":
    main()
