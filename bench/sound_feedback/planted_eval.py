"""Heard sound and hint on planted substitutions in native speech, ten languages (REPORT ONLY).

    python -m bench.sound_feedback.planted_eval [--set fleurs-test] [--lang all] [--per-clip 6]

FLEURS test clips of the contrast check (native speech). At seeded positions the reference is
made to expect a near sound C (at most two articulatory features from the native sound X,
alternatives cleared), so the recording "said X where C was expected". Measured: how often the
heard tier names X, how often the hint describes the change from C to X, and both at the default
confidence bars. This is native speech with clean examples of the other sound: an upper bound for
the nine languages without annotated learner substitutions, not a learner result.
Output: results/tables/sound_feedback_planted.json
"""
from __future__ import annotations

import argparse
import json
import warnings
import zlib
from pathlib import Path

import numpy as np

from bench.sound_feedback import dump as D
from bench.sound_feedback.common import ndiff
from pronunciada import sound_evidence as SE


def run_lang(lang: str, set_: str, per_clip: int) -> dict:
    from pronunciada import coach as Co
    from pronunciada.sound_feedback import tiers_for

    R = D.load(f"{set_}-{lang}", lpa=True)
    rows = []
    for uid in sorted(R):
        o = R[uid]
        if "error" in o or "lpa" not in o:
            continue
        lpa = o["lpa"].astype(np.float32)
        rng = np.random.default_rng(zlib.crc32(uid.encode()))
        n = len(o["ipa"])
        for i in sorted(rng.choice(n, min(per_clip, n), replace=False)):
            names, L = o["names"][i], o["L"][i].astype(np.float64)
            if not names or o["alt_index"][i] != 0:
                continue                                   # the native used an alternative or dropped it
            x = names[0]
            near = [k for k in range(1 + o["n_alt"][i], len(names))
                    if ndiff(x, names[k]) <= 2 and SE.canon(lang, names[k]) != SE.canon(lang, x)]
            if not near:
                continue
            k = int(near[int(rng.integers(len(near)))])
            c = names[k]
            keep = [k] + [q for q in range(len(names)) if q != k and (q == 0 or q > o["n_alt"][i])]
            nm, LL = [names[q] for q in keep], L[keep]
            span = Co.heard_candidate(Co.span_mean(lpa, int(o["start"][i]), int(o["end"][i])), c, [], lang)[0]
            t = tiers_for(nm, LL, 0, [], lang, c, span, o["slot_heard"][i])
            if t["heard"] is None:
                continue
            rows.append({"heard_right": SE.canon(lang, t["heard"]["ipa"]) == SE.canon(lang, x),
                         "heard_conf": t["heard"]["confidence"],
                         "hint_right": bool(t["hint"]) and SE.claim_right(t["hint"], c, x),
                         "hint_conf": t["hint"]["confidence"] if t["hint"] else np.nan})
    hr = np.array([r["heard_right"] for r in rows])
    hc = np.array([r["heard_conf"] for r in rows])
    tr = np.array([r["hint_right"] for r in rows])
    tc = np.array([r["hint_conf"] for r in rows])
    f = lambda m, v: float(v[m].mean()) if m.any() else None  # noqa: E731
    return {"planted": len(rows), "heard_right_always": float(hr.mean()),
            "heard_conf>=0.8": {"share": float((hc >= 0.8).mean()), "right": f(hc >= 0.8, hr)},
            "hint_right_always": float(tr.mean()),
            "hint_conf>=0.8": {"share": float((tc >= 0.8).mean()), "right": f(tc >= 0.8, tr)},
            "hint_conf>=0.9": {"share": float((tc >= 0.9).mean()), "right": f(tc >= 0.9, tr)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="fleurs-test")
    ap.add_argument("--lang", default="all")
    ap.add_argument("--per-clip", type=int, default=6)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    langs = list(D.LANGS) if a.lang == "all" else a.lang.split(",")
    out = {"protocol": __doc__.split("Output:")[0].strip(), "set": a.set, "languages": {}}
    for lg in langs:
        out["languages"][lg] = run_lang(lg, a.set, a.per_clip)
        e = out["languages"][lg]
        print(f"{lg}: n {e['planted']} heard {e['heard_right_always']:.3f} (conf>=0.8: {e['heard_conf>=0.8']}) "
              f"hint {e['hint_right_always']:.3f} (conf>=0.9: {e['hint_conf>=0.9']})", flush=True)
    if set(langs) == set(D.LANGS) and a.set == "fleurs-test":
        Path("results/tables/sound_feedback_planted.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
