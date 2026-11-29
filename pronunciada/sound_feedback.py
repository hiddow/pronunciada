"""Sound-level feedback in three tiers, each with its own confidence (numpy only).

NEW IN 1.1.6 AND SUBJECT TO CHANGE: the keys and the default bars of this result may still move
in a later release. The stable part of the sound-level additions is result.contrast()
(pronunciada.contrast).

    fb = result.sound_feedback()                       # sounds an expert would mark ("balanced")
    fb = result.sound_feedback(strict=True)            # also sounds another sound fits better than
    fb = result.sound_feedback(sounds=[(0, 1)])        # also report word 0, sound 1 whatever it scored

    {"schema_version": 1, "lang": "en", "sensitivity": "balanced", "bars": {"hint": 0.9, "heard": 0.8},
     "sounds": [...]}

One entry per reported sound:

  word, word_index, phone_index, syllable_index, position, expected, start, end, prob
  kind         "substitution" | "missing"
  flagged_by   ["rating"] the coaching score is over the sensitivity's bar (as result.coaching())
               ["contrast"] strict=True and another sound of the language fits better
               ["requested"] the caller asked for this sound
  off          tier 1, which sound was off: {"confidence": P(an expert would mark this sound)}
  hint         tier 2, a mouth-level hint: {"feature", "expected", "heard", "direction",
               "confidence", "tip_key", "text"}, or None when its confidence is under
               bars["hint"]; confidence = P(the sound that was said differs from the expected
               one in this way | it was replaced by another sound)
  heard        tier 3, the exact sound: {"ipa", "confidence", "runner_up"}, or None when its
               confidence is under bars["heard"]; confidence = P(an annotator would write this
               sound | the sound was replaced by another one)
  contrast     the strict two-way evidence against the best-fitting other sound:
               {"against", "prob", "margin"} (pronunciada.contrast). `against` is the competitor
               of that test, not a statement of what was said: that is `heard`, when present.
  tier         3 when `heard` is present, else 2 when `hint` is present, else 1
  tip_key, text  a default English sentence for that tier

The tiers stay silent unless they are confident. The default bars are the levels the held-out
check supports (three English learner sets, 6,498 annotated substitutions,
results/sound_feedback_2026-12.md): an exact sound at confidence 0.8 or more was right 94 % of the
time (given for 4 % of the substitutions); a hint at 0.9 or more was right 94 % of the time (given
for 9 %). bars={"hint": 0.8} gives more hints at 88 %; bars={"hint": 0.0, "heard": 0.0} returns
every tier with its confidence for the caller to judge.

hint and heard are None for a missing sound. Both confidences are conditional on the sound having
been replaced: whether it was off at all is tier 1. They were fitted on English learner speech
(speechocean762 train, pronunciada/data/coach/sound_feedback.json); for the other languages the
same formula is applied and has not been checked against annotated learner speech.

Nothing here changes a score: it reads the evidence cached on the result.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib import resources

import numpy as np

from . import coach as Co
from . import contrast as C
from . import sound_evidence as SE

SCHEMA_VERSION = 1
DEFAULT_BARS = {"hint": 0.9, "heard": 0.8}
STRICT_PROB = 0.5            # strict=True: report a sound when its open contrast score is below this


@lru_cache(maxsize=1)
def params() -> dict:
    p = resources.files("pronunciada").joinpath("data/coach/sound_feedback.json")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError):
        return {}


def tiers_for(names, L, n_alt, alt_w, lang: str, expected: str, span_cand, greedy, P: dict | None = None) -> dict:
    """{"heard": {...} | None, "hint": {...} | None, "contrast": {...} | None} of one table row
    (the shared computation of sound_feedback() and the benchmarks)."""
    P = params() if P is None else P
    out = {"heard": None, "hint": None, "contrast": None, "claims": []}
    he = SE.heard_evidence(names, L, n_alt, alt_w, lang) if names else None
    if he is None:
        return out
    m = -he["m_exp"]
    m = float(m) if np.isfinite(m) else (C.MARGIN_CLIP if m > 0 else -C.MARGIN_CLIP)
    out["contrast"] = {"against": he["heard"], "prob": round(C.pair_prob(lang, expected, he["heard"], m, False), 4),
                       "margin": round(m, 3)}
    if P.get("heard"):
        conf = float(SE.logistic(P["heard"], SE.heard_inputs(he, expected, span_cand, greedy, lang)))
        out["heard"] = {"ipa": he["heard"], "confidence": round(conf, 3), "runner_up": he["next"]}
    if P.get("hint"):
        best = None
        for cl in SE.feature_evidence(names, L, n_alt, alt_w, lang):
            conf = float(SE.logistic(P["hint"], SE.hint_inputs(cl, he)))
            d = {"feature": cl["feature"], "expected": cl["expected"], "heard": cl["heard"],
                 "direction": cl["direction"], "confidence": round(conf, 3), "via": cl["via"]}
            out["claims"].append(d)
            if best is None or conf > best["confidence"]:
                best = d
        out["hint"] = best
    return out


def _entry_text(e: dict) -> tuple[str, str]:
    from . import tips as T

    P = {"expected": e["expected"], "word": e["word"]}
    if e["kind"] == "missing":
        return "sound.missing", T.TEMPLATES["sound.missing"].format(**P)
    if e["tier"] == 3:
        key, extra = T.sound_tip_key(e["expected"], e["heard"]["ipa"], Co.A.diff(e["expected"], e["heard"]["ipa"]))
        return key, T.TEMPLATES[key].format(heard=e["heard"]["ipa"], **P, **extra)
    if e["tier"] == 2:
        return e["hint"]["tip_key"], e["hint"]["text"]
    return "sound.unclear", T.TEMPLATES["sound.unclear"].format(**P)


def sound_feedback(result, sensitivity: str = "balanced", strict: bool = False, sounds=None,
                   bars: dict | None = None) -> dict:
    """See the module docstring (new in 1.1.6, subject to change). sounds: iterable of
    (word_index, phone_index) to report as well. bars: {"hint": .., "heard": ..}, the confidence
    a tier needs to be given at all (default 0.9 / 0.8; 0.0 returns every tier)."""
    from . import tips as T

    if sensitivity not in Co.SENSITIVITIES:
        raise ValueError(f"sensitivity must be one of {Co.SENSITIVITIES}")
    c = getattr(result, "_pronunciada", None)
    if c is None or c.get("lpa") is None:
        raise ValueError("result has no cached evidence (was it produced by Scorer.score?)")
    mdl = Co.model()
    if not mdl:
        raise RuntimeError("pronunciada/data/coach/model.json is missing")
    unknown = set(bars or ()) - set(DEFAULT_BARS)
    if unknown:
        raise ValueError(f"bars: unknown key(s) {sorted(unknown)}; use 'hint' and 'heard'")
    bars = {**DEFAULT_BARS, **(bars or {})}
    ref, ev = c["ref"], c["ev"]
    lang = ref.lang
    g = Co.gate_params()
    omitted = {wi for wi, w in enumerate(result.words)
               if w.present_prob is not None and w.present_prob < g["missing_word_prob"]}
    X = Co.sound_inputs(result)
    D = Co.decide(X, lang, sensitivity, mdl, skip_words=omitted)
    tab = C.table(result)
    n = len(ref.phones)
    why: dict[int, list[str]] = {int(i): ["rating"] for i in np.flatnonzero(D["flag"])}
    rows: dict[int, dict] = {}

    def row(i: int) -> dict:
        if i not in rows:
            if X["cand"][i] is None:
                Co._add_heard(X, result, [i])  # noqa: SLF001
            rows[i] = tiers_for(tab.names[i], tab.L[i], tab.n_alt[i], tab.alt_w[i], lang, X["expected"][i],
                                X["cand"][i], ev.slots[i].heard)
        return rows[i]

    if strict:
        for i in range(n):
            if int(X["word"][i]) in omitted:
                continue
            ct = row(i)["contrast"]
            if ct is not None and ct["prob"] < STRICT_PROB:
                why.setdefault(i, []).append("contrast")
    for wi, k in (sounds or ()):
        if not 0 <= wi < len(ref.words):
            raise IndexError(f"word_index {wi} out of range")
        p0, p1 = ref.words[wi].phones
        if not 0 <= k < p1 - p0:
            raise IndexError(f"phone_index {k} out of range for word {wi}")
        why.setdefault(p0 + k, []).append("requested")
    mp, mthr = D["missing_prob"], (mdl.get("missing") or {}).get("threshold")
    out = []
    for i in sorted(why):
        wi, k = int(X["word"][i]), int(X["k"][i])
        w = result.words[wi]
        ph = w.phones[k]
        r = row(i)
        missing = D["kind"][i] == "missing" or (D["kind"][i] is None and mp is not None and mthr is not None
                                                and mp[i] >= mthr)
        e = {"word": w.text, "word_index": wi, "phone_index": k, "syllable_index": int(X["syl"][i]),
             "position": Co._position(k, len(w.phones)), "expected": X["expected"][i],  # noqa: SLF001
             "kind": "missing" if missing else "substitution", "flagged_by": why[i],
             "off": {"confidence": round(float(D["error_prob"][i]), 4)},
             "hint": None, "heard": None, "contrast": r["contrast"],
             "prob": round(float(ph.prob), 4), "start": ph.start, "end": ph.end}
        if not missing:
            # a tier is given only when it clears its bar: silent otherwise
            if r["heard"] is not None and r["heard"]["confidence"] >= bars["heard"]:
                e["heard"] = r["heard"]
            if r["hint"] is not None and r["hint"]["confidence"] >= bars["hint"]:
                h = {k2: v for k2, v in r["hint"].items() if k2 != "via"}
                h.update(T.hint_tip(h, e["expected"], w.text))
                e["hint"] = h
        e["tier"] = 3 if e["heard"] else 2 if e["hint"] else 1
        e["tip_key"], e["text"] = _entry_text(e)
        out.append(e)
    out.sort(key=lambda e: -e["off"]["confidence"])
    return {"schema_version": SCHEMA_VERSION, "lang": lang, "sensitivity": sensitivity, "bars": bars, "sounds": out}


def to_json(fb: dict, **kw) -> str:
    kw.setdefault("ensure_ascii", False)
    return json.dumps(fb, **kw)


__all__ = ["SCHEMA_VERSION", "DEFAULT_BARS", "sound_feedback", "tiers_for", "params", "to_json"]
