"""Mandarin per-character score (pronunciada/char_score.py, SyllableResult.prob), OMPAL DEV learners only.

    python -m bench.calib.train_char_score extract      # inputs through the package: OMPAL dev + the native guard set
    python -m bench.calib.train_char_score cv           # 5 speaker folds on OMPAL dev, then the guards on natives
    python -m bench.calib.train_char_score fit          # pronunciada/data/calib/char_zh.npz

Why: Pronunciada's Mandarin score per character was the word probability, which is calibrated on
native speech with planted word changes. On OMPAL the teachers mark single characters and four marks
in five are tones, so the word probability ranked the learners' characters worse than a system that
scores characters directly (results/learner_benchmark.md, 28 November 2026: any error 0.789 against
0.845, tone only 0.777 against 0.851).

Recipe, chosen on OMPAL dev (28 learners, cross-validated by speaker) and never on the test speakers:
gradient-boosted trees (the SMALL_GRID "s2" setting used for the other small models) from the 51
inputs of pronunciada.char_score.features to "the teachers marked the character wrong"; a character
with a wrong consonant or vowel counts SOUND_WEIGHT times, because those are one mark in five and an
unweighted model stops looking at the sounds (it then misses planted wrong-sound changes on native
recordings that the word probability catches). Tried on dev and left out, each worth 0.003 or less:
raw pitch contours, the rest of the utterance's evidence, the pooled encoder activations.

Guards, on FLEURS zh VALIDATION natives with planted changes (bench/calib/bias_grid.build_dev), the model
fitted on all of dev, against today's word probability read per character:
  1. natives' characters flagged at the threshold that flags 10 % of the dev learners' correct ones:
     not more than today's + 0.01
  2. planted wrong tone, AUC against the unchanged recordings' characters: not below today's
  3. planted far change: AUC within 0.01 of today's; near change: within 0.02 (the word probability
     stays the output for changed words; this score must not be blind to them)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

SOUND_WEIGHT = 3.0
PARAMS = "s2"
NAME = "char_zh"
_SC = None


def _init():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    global _SC
    import pronunciada

    _SC = pronunciada.Scorer("zh", threads=1)


def _one(r):
    from bench.eval_ompal import syllable_char_spans, word_char_spans

    try:
        res = _SC.score(r["audio"], r["text"])
    except ValueError:
        return r["id"], None
    X = res._pronunciada["char_X"]  # noqa: SLF001
    spans = word_char_spans(r["text"], [w.text for w in res.words])
    ci, wp = [], []
    for w, sp in zip(res.words, spans):
        cs = syllable_char_spans(sp, len(w.syllables)) if sp is not None else [None] * len(w.syllables)
        for c in cs:
            ci.append(c[0] if c is not None and c[1] - c[0] == 1 else -1)
            wp.append(float(w.prob))
    assert len(ci) == len(X)
    return r["id"], {"X": X.astype(np.float32), "ci": np.array(ci), "word_prob": np.array(wp)}


def _path(which):
    from bench.calib.common import calib_cache

    return calib_cache() / f"char_score_{which}.pkl"


def extract():
    from concurrent.futures import ProcessPoolExecutor

    from bench.calib import bias_grid as BG
    from bench.data import load
    from bench.pipeline.common import iter_parquet_audio

    dev = load("ompal", split="dev")
    assert all(r["split"] == "dev" for r in dev)
    guard = BG.dev_swap("zh")
    rows = {int(r["audio"].split(":")[2]) for r in guard}
    wav = dict(iter_parquet_audio(guard[0]["audio"].split(":")[1], rows))
    guard = [dict(r, audio=(wav[int(r["audio"].split(":")[2])], 16000)) for r in guard]
    for which, recs in (("dev", dev), ("guard", guard)):
        out = {}
        with ProcessPoolExecutor(5, initializer=_init) as ex:
            for i, o in ex.map(_one, recs, chunksize=4):
                out[i] = o
        meta = {r["id"]: {"speaker": r.get("speaker") or r.get("src"), "labels": r.get("labels")} for r in recs}
        _path(which).write_bytes(pickle.dumps({"out": out, "meta": meta}))
        print(which, len(out), "utterances,", sum(o is None for o in out.values()), "failed", flush=True)


def load_dev():
    d = pickle.loads(_path("dev").read_bytes())
    X, spk, y, seg, tone_only, cor, wp = [], [], [], [], [], [], []
    for i, o in d["out"].items():
        if o is None:
            continue
        units = d["meta"][i]["labels"]["units"]
        for k in np.flatnonzero((o["ci"] >= 0) & (o["ci"] < len(units)) & np.isfinite(o["X"][:, 0])):
            u = units[int(o["ci"][k])]
            X.append(o["X"][k]); spk.append(d["meta"][i]["speaker"]); wp.append(o["word_prob"][k])
            y.append(int(u["any_wrong"])); seg.append(int(u["seg_wrong"])); tone_only.append(int(u["tone_only"]))
            cor.append(int(u["correct"]))
    A = lambda v: np.asarray(v)  # noqa: E731
    return {"X": np.asarray(X, np.float64), "spk": A(spk), "y": A(y), "seg": A(seg).astype(bool),
            "tone_only": A(tone_only).astype(bool), "cor": A(cor).astype(bool), "word_prob": A(wp)}


def load_guard():
    d = pickle.loads(_path("guard").read_bytes())
    X, var, planted, wp = [], [], [], []
    for i, o in d["out"].items():
        if o is None:
            continue
        lab = d["meta"][i]["labels"]
        cs = lab.get("char_span_in_new_text")
        for k in np.flatnonzero((o["ci"] >= 0) & np.isfinite(o["X"][:, 0])):
            X.append(o["X"][k]); var.append(lab["variant"]); wp.append(o["word_prob"][k])
            planted.append(cs is not None and cs[0] == int(o["ci"][k]))
    return {"X": np.asarray(X, np.float64), "var": np.asarray(var), "planted": np.asarray(planted), "word_prob": np.asarray(wp)}


def _weights(d):
    return np.where(d["seg"], SOUND_WEIGHT, 1.0)


def _fit(X, y, w):
    from bench.calib.common import SMALL_GRID, fit

    return fit("prob", SMALL_GRID[PARAMS], X, y, [False] * X.shape[1], w)


def _aucs(d, bad):
    from bench.metrics import roc_auc

    out = {}
    for nm, pos in (("any", d["y"].astype(bool)), ("tone_only", d["tone_only"]), ("sound", d["seg"])):
        m = pos | d["cor"]
        out[nm] = float(roc_auc(pos[m].astype(int), bad[m]))
    return out


def _guard(g, bad_dev_correct, bad):
    from bench.metrics import roc_auc

    orig = g["var"] == "orig"
    out = {"native_flagged_at_learner_fa10": float(np.mean(bad[orig] > np.quantile(bad_dev_correct, 0.9)))}
    for v in ("tone", "swap_near", "swap_far"):
        pos, neg = bad[g["planted"] & (g["var"] == v)], bad[orig]
        out[v] = {"auc": float(roc_auc(np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int), np.r_[pos, neg])),
                  "hit_at_5pct_fa": float(np.mean(pos > np.quantile(neg, 0.95))), "n": int(len(pos))}
    return out


def cv():
    from bench.calib.common import raw, save_json, speaker_folds

    d, g = load_dev(), load_guard()
    w = _weights(d)
    z = np.zeros(len(d["y"]))
    for tr, te in speaker_folds(d["spk"]):
        z[te] = raw(_fit(d["X"][tr], d["y"][tr], w[tr]), d["X"][te])
    today = 1.0 - d["word_prob"]
    res = {"n": {"characters": int(len(z)), "speakers": int(len(set(d["spk"]))), "any_wrong": int(d["y"].sum()),
                 "tone_only": int(d["tone_only"].sum()), "sound": int(d["seg"].sum())},
           "dev_cv": {"word_prob_today": _aucs(d, today), "char_score": _aucs(d, z)}}
    us = np.unique(d["spk"])
    idx = {s: np.flatnonzero(d["spk"] == s) for s in us}
    rng = np.random.default_rng(0)
    D = []
    for _ in range(1000):
        i = np.concatenate([idx[s] for s in rng.choice(us, len(us))])
        dd = {k: v[i] for k, v in d.items() if k != "X"}
        a, b = _aucs(dd, z[i]), _aucs(dd, today[i])
        D.append([a[k] - b[k] for k in ("any", "tone_only", "sound")])
    D = np.array(D)
    res["dev_cv"]["delta"] = {k: {"value": float(D[:, j].mean()), "lo": float(np.quantile(D[:, j], 0.025)),
                                  "hi": float(np.quantile(D[:, j], 0.975))} for j, k in enumerate(("any", "tone_only", "sound"))}
    m = _fit(d["X"], d["y"], w)
    new, old = _guard(g, z[d["cor"]], raw(m, g["X"])), _guard(g, today[d["cor"]], 1.0 - g["word_prob"])
    res["guard"] = {"word_prob_today": old, "char_score": new}
    res["guard"]["pass"] = {
        "native_flagged": new["native_flagged_at_learner_fa10"] <= old["native_flagged_at_learner_fa10"] + 0.01,
        "tone": new["tone"]["auc"] >= old["tone"]["auc"],
        "swap_far": new["swap_far"]["auc"] >= old["swap_far"]["auc"] - 0.01,
        "swap_near": new["swap_near"]["auc"] >= old["swap_near"]["auc"] - 0.02}
    print(json.dumps(res, indent=1), flush=True)
    save_json("calib_char_score.json", res)
    return res, z


def fit_final():
    from bench.calib.common import choose_calib, export_trees, load_json, raw, save_json, ship_dir, speaker_folds, walker_parity
    from pronunciada import char_score as CS
    from pronunciada.calibrate import save_level

    res = load_json("calib_char_score.json")
    assert res and all(res["guard"]["pass"].values()), "run cv first; every guard must pass"
    d = load_dev()
    w = _weights(d)
    z = np.zeros(len(d["y"]))
    for tr, te in speaker_folds(d["spk"]):
        z[te] = raw(_fit(d["X"][tr], d["y"][tr], w[tr]), d["X"][te])
    cal, ece = choose_calib(z, d["y"], d["spk"])            # unweighted: P(a teacher marks it wrong) among learners
    m = _fit(d["X"], d["y"], w)
    dest = ship_dir() / f"{NAME}.npz"
    save_level(dest, CS.NUM, [], {}, {"err": {"kind": "prob", "trees": export_trees(m, d["X"].shape[1]), "calib": cal}},
               {"level": "character", "lang": "zh", "trained_on": "OMPAL dev learners (teacher marks per character)",
                "sound_weight": SOUND_WEIGHT, "params": PARAMS})
    out = {"walker_parity": walker_parity(m, d["X"]), "calib": {"kind": cal["kind"], "cv_ece": ece},
           "kb": round(dest.stat().st_size / 1024, 1)}
    res["fit"] = out
    save_json("calib_char_score.json", res)
    print(json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "cv", "fit"])
    a = ap.parse_args()
    {"extract": extract, "cv": cv, "fit": fit_final}[a.step]()


if __name__ == "__main__":
    main()
