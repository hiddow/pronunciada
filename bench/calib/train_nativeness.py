"""The nativeness model (pronunciada/nativeness.py): Common Voice TRAIN-split speakers only.

    python -m bench.calib.train_nativeness cv      # speaker-grouped CV and leave-one-language-out
    python -m bench.calib.train_nativeness dev     # the cv-real DEV half and the other checks
    python -m bench.calib.train_nativeness fit     # writes pronunciada/data/calib/nativeness.npz

Training data: bench/cv_native.py (Common Voice 22.0 train split, CC0: speakers who declare a native
or a non-native accent; German, French, English), run through bench.learnerbench.dump_inputs into
outputs/pronunciada-inputs-cv. Model: a ridge classifier on the standardised mean ++ std pooled
activations of the stacks LAYERS. Reference per language: median and robust spread of the raw score
on 200 FLEURS-train recordings (outputs/pronunciada-inputs-ref). Nothing here reads a test set: the
cv-real benchmark is built from Common Voice dev / test / invalidated clips, whose speakers are not
in the train split.

`dev` prints what the choice of the adjustment (config "nativeness") was based on:
  * cv-real DEV half: Test B (native vs non-native, de and en) and Test A (accepted vs rejected),
    AUC of the sentence total before and after;
  * speechocean762 TRAIN: Pearson of the English sentence total with the experts' before and after
    (it falls, so English is not adjusted);
  * the FITTING part of L3HK: speaker-level concordance with the listeners' ratings before and after
    (the model does not rank learners among themselves).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

LAYERS = ("enc1", "enc3", "enc5", "final")
ALPHA = 2e4
LOCALES = ("de", "fr", "en")


def adjust_for(lang: str) -> dict | None:
    """The shipped ramp of a language (config "nativeness"), None where the total is not adjusted."""
    from pronunciada import calibrate as C

    return C.config().get("nativeness", {}).get("langs", {}).get(lang)



def _out() -> Path:
    from bench.learnerbench import out_dir

    return out_dir("pronunciada-inputs").parent


def load(folder: str, recs: list[dict]):
    """(records with a dump, [n, D] activations of LAYERS, current sentence totals)."""
    keep, A, tot = [], [], []
    for r in recs:
        p = _out() / folder / f"{r['id']}.pkl"
        if not p.exists():
            continue
        o = pickle.loads(p.read_bytes())
        if o.get("status") != "Success" or any(k not in (o.get("utt_layers") or {}) for k in LAYERS):
            continue
        keep.append(r)
        A.append(np.concatenate([np.asarray(o["utt_layers"][k], np.float64) for k in LAYERS]))
        tot.append(o["sent"]["total"])
    return keep, np.array(A), np.array(tot, float)


def train_records() -> list[dict]:
    from bench import cv_build as CB

    d = CB.cache_root() / "data" / "cv-native"
    return [json.loads(ln) for loc in LOCALES for ln in open(d / f"records_{loc}.jsonl", encoding="utf-8") if ln.strip()]


def fit_model(A, y):
    from sklearn.linear_model import RidgeClassifier

    mu, sd = A.mean(0), A.std(0) + 1e-6
    m = RidgeClassifier(alpha=ALPHA).fit((A - mu) / sd, y)
    return {"mu": mu, "sd": sd, "W": m.coef_.ravel(), "b": float(m.intercept_[0])}


def raw(M, A):
    return ((A - M["mu"]) / M["sd"]) @ M["W"] + M["b"]


def auc(y, s):
    from bench.metrics import roc_auc

    return float(roc_auc(np.asarray(y, int), np.asarray(s, float)))


def reference(M, ref_jsonl: str) -> dict:
    recs = [json.loads(ln) for ln in open(ref_jsonl, encoding="utf-8") if ln.strip()]
    recs, A, _ = load("pronunciada-inputs-ref", recs)
    z, lang = raw(M, A), np.array([r["lang"] for r in recs])
    out = {}
    for lg in sorted(set(lang)):
        v = z[lang == lg]
        out[lg] = (float(np.median(v)), float(1.4826 * np.median(np.abs(v - np.median(v)))))
    return out


def cv():
    from sklearn.model_selection import GroupKFold

    from bench.calib.common import save_json

    recs, A, tot = load("pronunciada-inputs-cv", train_records())
    y = np.array([int(r["labels"]["native"]) for r in recs])
    spk, lang = np.array([r["speaker"] for r in recs]), np.array([r["lang"] for r in recs])
    L = sorted(set(lang))
    res = {"n": {lg: {"native": int(((lang == lg) & (y == 1)).sum()), "nonnative": int(((lang == lg) & (y == 0)).sum()),
                      "nonnative_speakers": len(set(spk[(lang == lg) & (y == 0)]))} for lg in L}}
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(A, y, spk):
        oof[te] = raw(fit_model(A[tr], y[tr]), A[te])
    res["current_sentence_total_auc"] = {lg: auc(y[lang == lg], tot[lang == lg]) for lg in L}
    res["speaker_cv_auc"] = {lg: auc(y[lang == lg], oof[lang == lg]) for lg in L}
    res["leave_language_out_auc"] = {lg: auc(y[lang == lg], raw(fit_model(A[lang != lg], y[lang != lg]), A[lang == lg])) for lg in L}
    print(json.dumps(res, indent=1), flush=True)
    save_json("calib_nativeness_cv.json", res)


def fit_ship(ref_jsonl: str):
    from bench.calib.common import save_json, ship_dir

    recs, A, _ = load("pronunciada-inputs-cv", train_records())
    y = np.array([int(r["labels"]["native"]) for r in recs])
    M = fit_model(A, y)
    ref = reference(M, ref_jsonl)
    # P(native) from the score in reference units: a logistic fit on the training speakers, out of fold
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    spk, lang = np.array([r["speaker"] for r in recs]), np.array([r["lang"] for r in recs])
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(A, y, spk):
        oof[te] = raw(fit_model(A[tr], y[tr]), A[te])
    u = np.array([(z - ref[lg][0]) / ref[lg][1] for z, lg in zip(oof, lang)])
    lr = LogisticRegression(C=1e3).fit(u[:, None], y)
    meta = {"layers": list(LAYERS), "alpha": ALPHA, "reference": {k: [round(a, 5), round(s, 5)] for k, (a, s) in ref.items()},
            "calibration": [round(float(lr.coef_[0, 0]), 5), round(float(lr.intercept_[0]), 5)],
            "trained_on": "Common Voice 22.0 train split (CC0), self-declared native / non-native accents: " + ", ".join(LOCALES),
            "reference_from": "FLEURS train, 200 recordings per language", "n_train": int(len(y))}
    dest = ship_dir() / "nativeness.npz"
    np.savez_compressed(dest, mu=M["mu"].astype(np.float32), sd=M["sd"].astype(np.float32), W=M["W"].astype(np.float32),
                        b=np.array([M["b"]], np.float64), meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8))
    out = {"kb": round(dest.stat().st_size / 1024, 1), "dims": int(A.shape[1]), **meta}
    save_json("calib_nativeness_fit.json", out)
    print(json.dumps(out), flush=True)


def dev(ref_jsonl: str, dev_jsonl: str):
    from bench.calib.common import save_json
    from bench.learnerbench import l3hk_records
    from bench.learnerbench import report as R
    from bench.learners.l3hk import part
    from bench.round19 import data as RD
    from pronunciada.nativeness import penalty

    recs, A, _ = load("pronunciada-inputs-cv", train_records())
    M = fit_model(A, np.array([int(r["labels"]["native"]) for r in recs]))
    ref = reference(M, ref_jsonl)

    def units(z, langs):
        return np.array([(a - ref[lg][0]) / ref[lg][1] for a, lg in zip(z, langs)])

    def adjusted(tot, u, lang):
        """The total with the ramp of `lang` (German's for a language that has none: what it would do there)."""
        a = adjust_for(lang) or adjust_for("de")
        return np.clip(tot - np.array([penalty(x, a["start"], a["width"], a["max"]) for x in u]), 0, 10)

    res = {"adjust": {lg: adjust_for(lg) for lg in ("de", "es", "fr", "en")}}
    d, Ad, td = load("pronunciada-inputs-cvdev", [json.loads(ln) for ln in open(dev_jsonl, encoding="utf-8") if ln.strip()])
    dl = np.array([r["lang"] for r in d]); dt = np.array([r["labels"]["test"] for r in d]); good = 1 - np.array([r["labels"]["label"] for r in d])
    u = units(raw(M, Ad), dl)
    for test in ("B", "A"):
        for lg in sorted(set(dl)):
            m = (dl == lg) & (dt == test)
            if m.sum() >= 40:
                res[f"cv_dev_{test}_{lg}"] = {"n": int(m.sum()), "total": auc(good[m], td[m]), "nativeness": auc(good[m], u[m]),
                                              "adjusted_total": auc(good[m], adjusted(td[m], u[m], lg)),
                                              "shipped": adjust_for(lg) is not None}
    U = RD.load("train", keep=["labels", "utt_layers", "sent"])
    Ae = np.array([np.concatenate([np.asarray(x["utt_layers"][k], np.float64) for k in LAYERS]) for x in U])
    ue = units(raw(M, Ae), ["en"] * len(U))
    te, ye = np.array([x["sent"]["total"] for x in U]), np.array([x["labels"]["sentence"]["total"] for x in U])
    res["speechocean762_train_total_pearson"] = {"total": RD.pearson(te, ye), "adjusted_total": RD.pearson(adjusted(te, ue, "en"), ye),
                                                 "nativeness": RD.pearson(ue, ye), "median_u": float(np.median(ue))}
    f, Af, tf = load("pronunciada-inputs", [r for r in l3hk_records() if part(r["speaker"]) == "fit"])
    fl = np.array([r["lang"] for r in f]); uf = units(raw(M, Af), fl)
    for lg in sorted(set(fl)):
        ix = np.flatnonzero(fl == lg)
        rr = [f[i] for i in ix]
        c = lambda v: float(R.SpeakerConcordance(np.asarray(v, float), np.array([r["labels"]["rating"] for r in rr], float),  # noqa: E731
                                                 [r["speaker"] for r in rr])(np.ones(len(rr))))
        res[f"l3hk_fit_{lg}"] = {"speakers": len({r["speaker"] for r in rr}), "total": c(tf[ix]), "nativeness": c(uf[ix]),
                                 "adjusted_total": c(adjusted(tf[ix], uf[ix], lg)), "median_u": float(np.median(uf[ix]))}
    print(json.dumps(res, indent=1), flush=True)
    save_json("calib_nativeness_dev.json", res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["cv", "dev", "fit"])
    ap.add_argument("--ref", help="JSONL of the FLEURS-train reference records (dumped to outputs/pronunciada-inputs-ref)")
    ap.add_argument("--dev", help="JSONL of the cv-real dev-half records (dumped to outputs/pronunciada-inputs-cvdev)")
    a = ap.parse_args()
    if a.step == "cv":
        cv()
    elif a.step == "fit":
        fit_ship(a.ref)
    else:
        dev(a.ref, a.dev)


if __name__ == "__main__":
    main()
