"""Calibration of the strict contrast score (pronunciada/data/coach/contrast.json).

    python -m bench.sound_feedback.contrast_fit [--lang all]

Fitted on FLEURS TRAIN native speech only (bench.sound_feedback.dump --set fleurs-train), with
planted two-way cases (bench/sound_feedback/common.py):
  named  the competitor is given. Positives: a native sound X against each near competitor C
         (at most two articulatory features apart). Negatives: the same position with the
         reference demanding C against X.
  open   no competitor given (the best other sound of the language is taken). Positives: the
         native sound. Negatives: one planted near sound per position (seeded), against its best
         competitor.
P(expected) = sigmoid(slope * clip(margin, +-40) + bias), classes weighted equally.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from bench.sound_feedback import dump as D
from bench.sound_feedback.common import logistic_fit, ndiff, open_margin, pair_samples

OUT = Path(__file__).resolve().parents[2] / "pronunciada" / "data" / "coach" / "contrast.json"


def samples(lang: str, set_: str = "fleurs-train"):
    R = {u: o for u, o in D.load(f"{set_}-{lang}").items() if "error" not in o}
    named_m, named_y, open_m, open_y = [], [], [], []
    for uid in sorted(R):
        o = R[uid]
        for _, _, m, y, _ in pair_samples(o):
            named_m.append(m)
            named_y.append(y)
        rng = np.random.default_rng(zlib.crc32(uid.encode()))
        for i, names in enumerate(o["names"]):
            if not names:
                continue
            _, m = open_margin(o, i)
            if np.isfinite(m):
                open_m.append(m)
                open_y.append(1)
            near = [k for k in range(1 + o["n_alt"][i], len(names)) if ndiff(names[0], names[k]) <= 2]
            if near:
                k = int(near[int(rng.integers(len(near)))])
                _, m = open_margin(o, i, expected_k=k)
                open_m.append(m)
                open_y.append(0)
    return len(R), (np.array(named_m), np.array(named_y)), (np.array(open_m), np.array(open_y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="all")
    a = ap.parse_args()
    langs = list(D.LANGS) if a.lang == "all" else a.lang.split(",")
    out = {"version": 1, "margin_clip": 40.0,
           "fitted_on": "FLEURS train native speech, planted two-way contrasts (bench/sound_feedback/contrast_fit.py)",
           "langs": {}}
    pool = {"named": [[], []], "open": [[], []]}
    for lg in langs:
        n, named, opn = samples(lg)
        e = {"clips": n}
        for key, (m, y) in (("named", named), ("open", opn)):
            s, b = logistic_fit(m, y)
            e[key] = {"slope": round(s, 4), "bias": round(b, 4), "n": int(len(m))}
            pool[key][0].append(m)
            pool[key][1].append(y)
        out["langs"][lg] = e
        print(lg, e, flush=True)
    out["default"] = {}
    for key in ("named", "open"):
        s, b = logistic_fit(np.concatenate(pool[key][0]), np.concatenate(pool[key][1]))
        out["default"][key] = {"slope": round(s, 4), "bias": round(b, 4)}
    if set(langs) == set(D.LANGS):
        OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", OUT)
    else:
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
