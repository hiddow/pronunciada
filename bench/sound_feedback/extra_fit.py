"""Calibration of the extra-sound evidence (results/tables/sound_feedback_extra_bars.json; the
evidence was measured and left out of the package, see bench/sound_feedback/extra_sounds.py).

    python -m bench.sound_feedback.extra_fit collect --lang all [--clips 150] [--workers 3]
    python -m bench.sound_feedback.extra_fit fit

collect (FLEURS TRAIN dumps, native speech; cached under <dump dir>/extra_<clips>.pkl):
  natives   every gap of the unchanged reference (margin of the best inserted sound)
  planted   up to 4 seeded positions per clip: that sound is taken out of the reference, so the
            recording now has one sound more than its text; the margin at that gap, and the best
            inserted sound (the truth is the removed sound)
fit: per language the slope of a logistic of planted against native gaps on the margin; the bias is
set so that confidence 0.5 (the reporting bar) is the margin that 0.5 % of native gaps reach. The
confidence is therefore a monotone score of the evidence with a fixed meaning at 0.5, not a
probability; what share of reported extras is real is measured on annotated learner speech.
"""
from __future__ import annotations

import argparse
import json
import pickle
import zlib

import numpy as np

from bench.sound_feedback import dump as D

NATIVE_FA = 0.005
PER_CLIP = 4


def collect_lang(a):
    lang, n_clips, set_ = a
    import warnings

    warnings.simplefilter("ignore")
    from bench.sound_feedback.extra_sounds import slot_gap_margins
    from pronunciada.lattice import slots_from_reference
    from pronunciada.text import get_g2p

    d = D.out_dir(f"{set_}-{lang}")
    out = d / f"extra_{n_clips}.pkl"
    if out.exists():
        return lang
    R = D.load(f"{set_}-{lang}", lpa=True)
    g2p = get_g2p(lang)
    nat, pl = [], []
    for uid in sorted(R)[:n_clips]:
        o = R[uid]
        if "error" in o or "lpa" not in o:
            continue
        ref = g2p(o["text"])
        if [p.ipa for p in ref.phones] != o["ipa"]:
            continue
        lpa = o["lpa"].astype(np.float32)
        slots = slots_from_reference(ref)
        gaps, m, best = slot_gap_margins(lpa, slots, lang)
        nat.append({"utt": uid, "m": m.astype(np.float32), "n": len(slots)})
        rng = np.random.default_rng(zlib.crc32(uid.encode()))
        n = len(slots)
        for j in sorted(rng.choice(n, min(PER_CLIP, n), replace=False)):
            if slots[j].skippable:
                continue
            red = slots[:j] + slots[j + 1:]
            if not red:
                continue
            _, mm, bb = slot_gap_margins(lpa, red, lang, gaps=[j - 1])
            pl.append({"utt": uid, "j": int(j), "truth": o["ipa"][j], "m": float(mm[0]), "best": bb[0],
                       "native_m_left": float(m[j]), "native_m_right": float(m[j + 1])})
    out.write_bytes(pickle.dumps({"natives": nat, "planted": pl}))
    return lang


def load(lang, n_clips, set_="fleurs-train"):
    return pickle.loads((D.out_dir(f"{set_}-{lang}") / f"extra_{n_clips}.pkl").read_bytes())


def fit_lang(lang, n_clips):
    from sklearn.linear_model import LogisticRegression

    X = load(lang, n_clips)
    neg = np.clip(np.concatenate([r["m"] for r in X["natives"]]).astype(float), -40, 40)
    pos = np.clip(np.array([r["m"] for r in X["planted"]], float), -40, 40)
    m = np.r_[pos, neg]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(m[:, None], y)
    slope = float(lr.coef_[0, 0])
    thr = float(np.quantile(neg, 1 - NATIVE_FA))
    bias = -slope * thr
    at = pos >= thr
    name_ok = np.mean([r["best"] == r["truth"] for r in X["planted"] if r["m"] >= thr]) if at.any() else float("nan")
    return {"slope": round(slope, 4), "bias": round(float(bias), 4), "bar": 0.5, "margin_at_bar": round(thr, 3),
            "native_gaps": int(len(neg)), "planted": int(len(pos)),
            "planted_found_at_bar": round(float(np.mean(at)), 4),
            "planted_sound_named_right": round(float(name_ok), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("collect", "fit"))
    ap.add_argument("--lang", default="all")
    ap.add_argument("--clips", type=int, default=150)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--set", default="fleurs-train")
    a = ap.parse_args()
    langs = list(D.LANGS) if a.lang == "all" else a.lang.split(",")
    if a.cmd == "collect":
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(min(a.workers, 3), max_tasks_per_child=1) as ex:
            for lg in ex.map(collect_lang, [(lg, a.clips, a.set) for lg in langs]):
                print("collected", lg, flush=True)
        return
    from bench.sound_feedback.extra_sounds import BARS

    P = {"native_gap_rate_at_bar": NATIVE_FA,
         "fitted_on": f"FLEURS train, {a.clips} native recordings per language, planted "
         "(bench/sound_feedback/extra_fit.py)", "langs": {},
         "note": "Extra-sound evidence was measured and left out of the 1.1.6 package "
         "(results/sound_feedback_2026-12.md, part 4); these bars are kept to reproduce that measurement."}
    for lg in langs:
        P["langs"][lg] = fit_lang(lg, a.clips)
        print(lg, P["langs"][lg], flush=True)
    if set(langs) == set(D.LANGS):
        BARS.write_text(json.dumps(P, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", BARS)


if __name__ == "__main__":
    main()
