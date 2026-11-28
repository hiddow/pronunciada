"""Native check of the nativeness adjustment through the real scorer: FLEURS VALIDATION natives (their
sentence total must not fall by more than 0.3 at the median) and the cv-real DEV half (Test B / Test A).

    python -m bench.calib.native_nativeness_check [--langs de,es,fr] [--n 150]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

MAX_DROP = 0.3


def main():
    from bench import cv_build as CB
    from bench.calib.common import save_json
    from bench.metrics import roc_auc
    from bench.pipeline.common import iter_parquet_audio, records
    from pronunciada.scorer import Scorer

    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="de,es,fr")
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    out = {}
    for lang in a.langs.split(","):
        os.environ.pop("PRONUNCIADA_NATIVENESS", None)
        on = Scorer(lang, threads=3)
        os.environ["PRONUNCIADA_NATIVENESS"] = "0"
        off = Scorer(lang, threads=3)
        os.environ.pop("PRONUNCIADA_NATIVENESS", None)
        assert on.nativeness is not None and off.nativeness is None
        recs = records("fleurs-validation", lang=lang)
        rng = np.random.default_rng(0)
        recs = [recs[i] for i in sorted(rng.choice(len(recs), min(a.n, len(recs)), replace=False))]
        by = {int(r["audio"].split(":")[2]): r for r in recs}
        A, B, U = [], [], []
        for i, wav in iter_parquet_audio(recs[0]["audio"].split(":")[1], set(by)):
            try:
                x, y = on.score((wav, 16000), by[i]["text"]), off.score((wav, 16000), by[i]["text"])
            except ValueError:
                continue
            A.append(x.scores["total"] * 10)
            B.append(y.scores["total"] * 10)
            U.append(x._pronunciada["nativeness_u"])  # noqa: SLF001
        A, B, U = np.array(A), np.array(B), np.array(U, float)
        o = {"fleurs_validation": {"n": len(A), "median_total_off": float(np.median(B)), "median_total_on": float(np.median(A)),
                                   "median_delta": float(np.median(A) - np.median(B)), "share_adjusted": float(np.mean(A < B - 1e-9)),
                                   "median_u": float(np.median(U)), "p10_u": float(np.percentile(U, 10))}}
        o["fleurs_validation"]["pass"] = bool(o["fleurs_validation"]["median_delta"] >= -MAX_DROP)
        dev = [r for r in CB.load_manifest(CB.LOCALES, half="dev") if r["lang"] == lang]
        S = {}
        for r in dev:
            try:
                x, y = on.score(r["audio"], r["sentence"]), off.score(r["audio"], r["sentence"])
            except ValueError:
                continue
            S[r["id"]] = (r["test"], r["label"], x.scores["total"], y.scores["total"])
        for test in ("A", "B"):
            v = [s for s in S.values() if s[0] == test]
            if len(v) >= 40:
                good = 1 - np.array([s[1] for s in v])
                o[f"cv_dev_{test}"] = {"n": len(v), "auc_total_off": float(roc_auc(good, np.array([s[3] for s in v]))),
                                       "auc_total_on": float(roc_auc(good, np.array([s[2] for s in v])))}
        out[lang] = o
        print(lang, json.dumps(o), flush=True)
    save_json("calib_nativeness_native_check.json", out)


if __name__ == "__main__":
    main()
