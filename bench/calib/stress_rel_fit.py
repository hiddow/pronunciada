"""A reliability-weighted stress factor for the word probability (the round-19 German recipe), per language.

    python -m bench.calib.stress_rel_fit collect [--lang en]   # rows: FLEURS validation natives + 2 planted stress errors per clip
    python -m bench.calib.stress_rel_fit fit [--lang en]       # trade-off curve on the check fold, the pre-set rule picks the point
    python -m bench.calib.stress_rel_fit save [--lang en]      # pronunciada/data/calib/stress_rel/<lang>.json

English first (29 November 2026); the same script fits any language with a word-stress channel.

Why: on FLEURS en validation (natives) 13 % of the words Pronunciada flags are flagged by the stress
factor alone, and taking the factor out of the word probability made planted wrong words EASIER to find
(near changes: AUC 0.982 -> 0.985, caught at 5 % false alarms 0.91 -> 0.94), because the stress
judgement is unreliable on short, unvoiced or fast words. Same remedy as German in round 19
(pronunciada/stress_rel.py, bench/round19/stress_fit.py): recalibrate the factor on the stress evidence
and the reliability of the pitch / energy evidence for the word, then shift it towards acceptance.

Data: the FLEURS en validation clips of bench/calib/bias_grid.build_dev (unchanged text), split into a
fit and a check fold by clip. Only WordResult.prob reads the new factor; stress_prob (word and syllable)
and the coaching stress items keep the shipped channel.

Rule, the German one, fixed before the check fold was read: among settings whose check-fold share of
native words lowered by stress below 0.8 falls by >= 50 % and whose check-fold stress-error AUC is
>= shipped - 0.01, take the highest stress-error AUC (ties: the larger fall).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np

LANG = "en"
_SC = None


def _dest() -> Path:
    return Path(__file__).resolve().parents[2] / "pronunciada" / "data" / "calib" / "stress_rel" / f"{LANG}.json"


def _cal() -> Path:
    return _dest().parents[1] / "prosody" / f"{LANG}.json"


def _work() -> Path:
    from bench.calib.common import calib_cache

    return calib_cache() / f"stress_rel_{LANG}_rows.pkl"


def fold(src: str) -> str:
    return "fit" if int(hashlib.sha256(f"stress-rel-{LANG}:{src}".encode()).hexdigest(), 16) % 2 == 0 else "check"


def _init(lang):
    global LANG
    LANG = lang
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    os.environ["PRONUNCIADA_STRESS_REL"] = "0"          # rows are collected with the shipped channel
    global _SC
    import pronunciada

    _SC = pronunciada.Scorer(LANG, threads=1)


def _one(it):
    from bench.corrupt import NotApplicable, corrupt
    from bench.pipeline.common import stable_seed
    from bench.pipeline.evalctl import inventory
    from bench.round19.stress_collect import word_rows

    try:
        res = _SC.score(it["audio"], it["text"])
    except ValueError:
        return []
    item = {"id": it["id"], "source": "fleurs", "fold": fold(it["src"]), "speaker": it["src"]}
    rows = word_rows(res, [False] * len(res.words), item, "clean")
    ref = res._pronunciada["ref"]  # noqa: SLF001
    try:
        cor = corrupt(ref, ["stress"], inventory(LANG), n_errors=2, seed=stable_seed(it["id"], "stress", "rel-en"), strict=False)
    except NotApplicable:
        return rows
    if cor.errors:
        rows += word_rows(_SC.score(it["audio"], cor.ref), list(cor.word_wrong), item, "stress")
    return rows


def collect():
    from concurrent.futures import ProcessPoolExecutor

    from bench.calib import bias_grid as BG
    from bench.pipeline.common import iter_parquet_audio

    recs = [r for r in BG.dev_swap(LANG) if r["labels"]["variant"] == "orig"]
    by = {}
    for r in recs:
        _, path, row = r["audio"].split(":")
        by.setdefault(path, set()).add(int(row))
    wav = {(p, i): w for p, rows in by.items() for i, w in iter_parquet_audio(p, rows)}
    items = [dict(r, audio=(wav[(r["audio"].split(":")[1], int(r["audio"].split(":")[2]))], 16000)) for r in recs]
    rows = []
    with ProcessPoolExecutor(4, initializer=_init, initargs=(LANG,)) as ex:
        for rs in ex.map(_one, items, chunksize=4):
            rows += rs
    _work().write_bytes(pickle.dumps(rows))
    print("clips", len(items), "rows", len(rows), "planted", sum(r["ref"] == "stress" and r["wrong"] for r in rows), flush=True)


def fit():
    from bench.calib.common import save_json
    from bench.round19 import stress_fit as SF

    SF.CAL = _cal()
    rows = pickle.loads(_work().read_bytes())
    rows = [r for r in rows if r["ref"] == "clean" or r["wrong"]]
    ft, ck = [r for r in rows if r["fold"] == "fit"], [r for r in rows if r["fold"] == "check"]
    Ff, Rf = SF.table(ft)
    Fc, Rc = SF.table(ck)
    par = SF.fit_rel(Ff, Rf, np.array([int(r["wrong"]) for r in ft]), np.array([r["ref"] == "clean" for r in ft]))
    curves, base = [], None
    grid = [(f, k) for f in ("knee", "rel") for k in SF.KNEES] + [("relshift", d) for d in SF.SHIFTS] + [("shift", d) for d in SF.SHIFTS]
    for fam, k in grid:
        res = {"family": fam, "knee": k}
        for tag, rs, F, R in (("fit", ft, Ff, Rf), ("check", ck, Fc, Rc)):
            if fam in ("relshift", "shift"):
                fac = 1 / (1 + np.exp(-(SF.logit(SF.rel_pp(par, F, R) if fam == "relshift" else SF.shipped_pp(F)) + k)))
            else:
                pp = SF.shipped_pp(F) if fam == "knee" else SF.rel_pp(par, F, R)
                fac = np.minimum(1.0, pp / k) if k > 0 else pp
            res[tag] = SF.metrics(rs, fac)
        if fam == "knee" and k == 0.0:
            base = res
        curves.append(res)
    b = base["check"]
    print(f"shipped (check): natives lowered by stress @0.8 {100 * b['native_by_stress_0.8']:.2f} % @0.5 {100 * b['native_by_stress_0.5']:.2f} %"
          f"  stress AUC {b['stress_auc']:.4f} hit5 {b['stress_hit5']:.3f} (n err {b['n_err']}, natives {b['n_native']})")
    ok = []
    for c in curves:
        m = c["check"]
        c["reduction_0.8"] = 1 - m["native_by_stress_0.8"] / max(b["native_by_stress_0.8"], 1e-9)
        c["d_auc"] = m["stress_auc"] - b["stress_auc"]
        print(f"{c['family']:8s} k {c['knee']:.2f}: by-stress @0.8 {100 * m['native_by_stress_0.8']:.2f} % (-{100 * c['reduction_0.8']:.0f} %) "
              f"@0.5 {100 * m['native_by_stress_0.5']:.2f} %  AUC {m['stress_auc']:.4f} ({c['d_auc']:+.4f}) hit5 {m['stress_hit5']:.3f}")
        if c["reduction_0.8"] >= 0.5 and c["d_auc"] >= -0.01:
            ok.append(c)
    pick = max(ok, key=lambda c: (round(c["check"]["stress_auc"], 4), c["reduction_0.8"])) if ok else None
    print("pick:", None if pick is None else (pick["family"], pick["knee"]))
    save_json(f"stress_rel_{LANG}_curve.json", {"rel": par, "curves": curves,
                                               "pick": None if pick is None else {"family": pick["family"], "knee": pick["knee"]}})


def save():
    from bench.calib.common import load_json
    from bench.round19 import stress_fit as SF

    d = load_json(f"stress_rel_{LANG}_curve.json")
    assert d and d["pick"] and d["pick"]["family"] == "relshift", d and d["pick"]
    rows = [r for r in pickle.loads(_work().read_bytes()) if (r["ref"] == "clean" or r["wrong"]) and r["fold"] == "fit"]
    R = np.array([[r["voiced_share"], r["voicing"], r["energy_db"], np.log(max(1, r["n_syl"])),
                   r["snr_db"] if r["snr_db"] is not None else np.nan, r["rate"]] for r in rows], np.float64)
    _, R2 = SF.table(rows)
    assert np.allclose(R2.mean(0), np.array(d["rel"]["rel_mu"]))
    out = {"lang": LANG, **d["rel"], "rel_median": np.nanmedian(R, 0).tolist(), "shift": float(d["pick"]["knee"]),
           "features": "[min stress logit, second min, n scored syllables] + min logit x standardised reliability + reliability",
           "fit_on": f"FLEURS {LANG} validation, fit fold: native words and 2 planted stress errors per clip (bench/calib/stress_rel_fit.py)"}
    _dest().write_text(json.dumps(out, indent=1) + "\n")
    print("written", _dest().name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "fit", "save"])
    ap.add_argument("--lang", default="en")
    a = ap.parse_args()
    LANG = a.lang
    {"collect": collect, "fit": fit, "save": save}[a.step]()
