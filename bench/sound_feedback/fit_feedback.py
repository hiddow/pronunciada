"""Confidence models of the "what it sounded like" and mouth-level hint tiers
(pronunciada/data/coach/sound_feedback.json).

    python -m bench.sound_feedback.fit_feedback            # cross-validation table + final fit

Fitted on speechocean762 TRAIN only: the sounds whose expert annotation names the sound that was
said instead (`mispronunciations` with a pronounced phone, 860 after mapping). L2-ARCTIC, EpaDB
and the speechocean762 test part are not read here.
  heard   P(the best other sound of the candidate table is the sound the annotator wrote)
  hint    P(the claimed change of one articulatory feature is what the annotated sound shows),
          one row per (substitution, feature claim); at run time the claim with the highest
          confidence is the hint
Both are logistic regressions on the inputs of pronunciada.sound_evidence (HEARD_INPUTS,
HINT_INPUTS), standardised, C = 0.1 / 1.0. The cross-validation is 5-fold by speaker.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bench.sound_feedback import dump as D
from bench.sound_feedback.rows import cmp, coverage_curve, exact, is_sub, learner_rows
from pronunciada import sound_evidence as SE

OUT = Path(__file__).resolve().parents[2] / "pronunciada" / "data" / "coach" / "sound_feedback.json"
C_HEARD, C_HINT = 0.1, 1.0


def attach(rows: list[dict], name: str, lang: str = "en") -> list[dict]:
    """Add the run-time inputs to learner rows (needs the dump for the greedy span decode)."""
    O = D.load(name)
    for r in rows:
        o = O[r["utt"]]
        i = r["i"]
        names = o["names"][i]
        he = SE.heard_evidence(names, o["L"][i], o["n_alt"][i], o["alt_w"][i], lang) if names else None
        r["he"] = he
        r["x_heard"] = SE.heard_inputs(he, r["expected"], o["cand"][i], o["slot_heard"][i], lang) if he else None
        r["x_hint"] = [SE.hint_inputs(c, he) for c in r["features"]] if he else []
    return rows


def _fit(X, y, C):
    from sklearn.linear_model import LogisticRegression

    X = np.asarray(X, float)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    m = LogisticRegression(C=C, max_iter=5000).fit((X - mu) / sd, np.asarray(y, int))
    return {"mean": [round(float(v), 6) for v in mu], "scale": [round(float(v), 6) for v in sd],
            "coef": [round(float(v), 6) for v in m.coef_[0]], "intercept": round(float(m.intercept_[0]), 6)}


def fit_models(S: list[dict]) -> dict:
    Xh = [r["x_heard"] for r in S]
    yh = [exact(r, r["heard"]) for r in S]
    Xc, yc = [], []
    for r in S:
        for c, x in zip(r["features"], r["x_hint"]):
            Xc.append(x)
            yc.append(SE.claim_right(c, r["expected"], cmp(r["truth"])))
    return {"heard": {"inputs": list(SE.HEARD_INPUTS), **_fit(Xh, yh, C_HEARD)},
            "hint": {"inputs": list(SE.HINT_INPUTS), **_fit(Xc, yc, C_HINT)}}


def apply(M: dict, r: dict) -> dict:
    """{"heard_conf", "hint", "hint_conf", "hint_right", "heard_right"} for one substitution row."""
    out = {"heard_conf": SE.logistic(M["heard"], r["x_heard"]) if r["x_heard"] else np.nan,
           "heard_right": exact(r, r["heard"]), "hint": None, "hint_conf": np.nan, "hint_right": False}
    if r["x_hint"]:
        P = [SE.logistic(M["hint"], x) for x in r["x_hint"]]
        k = int(np.argmax(P))
        c = r["features"][k]
        out.update(hint=c, hint_conf=float(P[k]),
                   hint_right=bool(r["truth"]) and SE.claim_right(c, r["expected"], cmp(r["truth"])))
    return out


def summary(res: list[dict], n_total: int) -> dict:
    out = {}
    for tier in ("heard", "hint"):
        conf = np.array([o[f"{tier}_conf"] for o in res])
        right = np.array([o[f"{tier}_right"] for o in res])
        ok = np.isfinite(conf)
        cv = coverage_curve(conf[ok], right[ok], n_total)
        e = {"right_when_always_given": cv["all"][0], "given": int(ok.sum())}
        for t in (0.9, 0.8, 0.7):
            e[f"coverage_at_{int(t * 100)}"] = cv[t][0]
        for lo in (0.9, 0.8, 0.7, 0.5):
            k = ok & (conf >= lo)
            e[f"conf>={lo}"] = {"share_of_substitutions": float(k.sum() / n_total), "n": int(k.sum()),
                                "right": float(right[k].mean()) if k.any() else None}
        out[tier] = e
    return out


def main():
    from sklearn.model_selection import GroupKFold

    rows = attach(learner_rows("so762-train"), "so762-train")
    S = [r for r in rows if is_sub(r) and r["x_heard"]]
    spk = np.array([r["spk"] for r in S])
    res = [None] * len(S)
    for tr, te in GroupKFold(5).split(np.zeros(len(S)), None, spk):
        M = fit_models([S[j] for j in tr])
        for j in te:
            res[j] = apply(M, S[j])
    cv = summary(res, len(S))
    print(json.dumps(cv, indent=1))
    M = fit_models(S)
    if OUT.exists():                       # keep the parts other scripts fitted (extra sounds)
        M = {**{k: v for k, v in json.loads(OUT.read_text()).items() if k not in ("heard", "hint")}, **M}
    M.update(version=1, fitted_on=f"speechocean762 train, {len(S)} annotated substitutions with a named sound "
             "(bench/sound_feedback/fit_feedback.py)", cv_by_speaker=cv, n=len(S))
    OUT.write_text(json.dumps(M, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
