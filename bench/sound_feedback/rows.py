"""Per-sound rows of a learner dump (bench.sound_feedback.dump) for the heard / hint work."""
from __future__ import annotations

import numpy as np

from bench.sound_feedback import dump as D
from pronunciada import articulatory as A
from pronunciada import sound_evidence as SE

CMP = {"ʌ": "ə", "ə˞": "ɜ˞", "ɒ": "ɑ", "l̴": "l"}       # symbols folded before comparing with annotators


def cmp(p):
    return CMP.get(p, p) if p else p


def learner_rows(name: str, lang: str = "en") -> list[dict]:
    """One dict per reference sound that the annotation was aligned to."""
    R = D.load(name)
    rows = []
    for uid in sorted(R):
        o = R[uid]
        if "error" in o or "labels" not in o:
            continue
        lab = o["labels"]
        n = len(o["ipa"])
        nf = (o["end"] - o["start"]).astype(int)
        for i in range(n):
            if lab["label"][i] is None:
                continue
            names, L = o["names"][i], o["L"][i]
            he = SE.heard_evidence(names, L, o["n_alt"][i], o["alt_w"][i], lang) if names else None
            fe = SE.feature_evidence(names, L, o["n_alt"][i], o["alt_w"][i], lang) if names else []
            exp = o["ipa"][i]
            rows.append({
                "utt": uid, "spk": lab.get("speaker"), "i": i, "expected": exp, "label": lab["label"][i],
                "truth": lab["truth"][i], "acc": float(lab["acc"][i]), "vowel": A.features(exp)["type"] == "vowel",
                "alts": [a for a, _ in o["alts"][i]],
                "error_prob": float(o["error_prob"][i]), "prob": float(o["prob"][i]),
                "missing_prob": None if o["missing_prob"] is None else float(o["missing_prob"][i]),
                "llr_sub": float(o["llr_sub"][i]), "llr_del": float(o["llr_del"][i]), "n_frames": int(nf[i]),
                "old_flag": {s: bool(d["flag"][i]) for s, d in o["old"].items()},
                "old_kind": o["old"]["balanced"]["kind"][i],
                "old_heard": {s: d["heard"][i] for s, d in o["old"].items()},
                "old_cand": o["cand"][i], "old_lr": float(o["lh"][i] - o["le"][i]),
                "heard": he and he["heard"], "m_exp": he["m_exp"] if he else np.nan,
                "m_next": he["m_next"] if he else np.nan, "next": he and he["next"], "features": fe,
                "attr": {h: o["attr"][h][i] for h in o.get("attr", {})}, "word": int(o["word"][i]),
                "n_word_phones": int(o["word_phones"][o["word"][i]][1] - o["word_phones"][o["word"][i]][0]),
                "n_words": len(o["word_text"]), "T": o["T"]})
    return rows


def is_sub(r) -> bool:
    """An annotated substitution whose heard sound is known and differs from the expected one."""
    return r["label"] == "sub" and r["truth"] not in (None, "") and cmp(r["truth"]) != cmp(r["expected"])


def exact(r, heard) -> bool:
    return bool(heard) and is_sub(r) and cmp(heard) == cmp(r["truth"])


def coverage_curve(score, right, n_total: int, targets=(0.9, 0.8, 0.7)):
    """Sort claims by score (best first). Returns {accuracy target: (coverage of n_total, number
    of claims, score threshold)} for the largest prefix whose accuracy is at least the target
    (prefixes of at least 20 claims), plus the accuracy with every claim made."""
    score, right = np.asarray(score, float), np.asarray(right, bool)
    o = np.argsort(-score, kind="stable")
    r = right[o]
    acc = np.cumsum(r) / np.arange(1, len(r) + 1)
    out = {"all": (float(acc[-1]) if len(r) else float("nan"), len(r))}
    for t in targets:
        ok = np.flatnonzero((acc >= t) & (np.arange(1, len(r) + 1) >= 20))
        if len(ok):
            k = int(ok[-1])
            out[t] = (float(r[:k + 1].sum() / n_total), k + 1, float(score[o][k]))
        else:
            out[t] = (0.0, 0, float("nan"))
    return out
