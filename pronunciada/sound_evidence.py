"""Evidence for the feedback tiers of pronunciada.sound_feedback (new in 1.1.6, subject to change),
read off the candidate table of pronunciada.contrast (numpy only; pure functions shared by pronunciada.sound_feedback and bench/sound_feedback).

For one reference sound the table holds the log-likelihood of the utterance with each sound of
the language at that position. From it:

* `heard_evidence`: the best other sound, how much better it fits than the expected sound
  (`m_exp`) and than the runner-up (`m_next`): the inputs of the "exact sound" confidence;
* `feature_evidence`: for every articulatory feature of the expected sound, the candidates are
  grouped by their value of that feature; the margin is the best group that changes the feature
  against the group that keeps it. "The best explanation that keeps the voicing is much worse
  than the best that changes it" holds even when the model cannot decide which voiceless sound
  it was, which is what makes the mouth-level hint more robust than the exact sound.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import articulatory as A

# sounds a learner need not tell apart (allophones the front-end writes separately)
EQUIV = {"en": (("l", "l̴"),)}
CONSONANT_FEATURES = ("voicing", "place", "manner", "aspirated", "lateral", "palatalised", "long")
VOWEL_FEATURES = ("height", "backness", "rounded", "nasal", "long", "rhotic", "glide")
ORDINAL = {"height": tuple(A.HEIGHTS), "backness": tuple(A.BACKNESS)}
NO_NEXT = 30.0               # m_next when there is no second competitor


@lru_cache(maxsize=None)
def canon(lang: str, ipa: str) -> str:
    """Representative of the sound's equivalence class (the first member)."""
    for grp in EQUIV.get(lang, ()):
        if ipa in grp:
            return grp[0]
    return ipa


@lru_cache(maxsize=8192)
def value(ipa: str, feature: str):
    """The sound's value of one feature; `glide` is reduced to has / has not."""
    try:
        f = A.features(ipa)
    except KeyError:
        return None
    v = f.get(feature)
    if feature == "glide":
        return bool(v)
    return v


def feature_names(ipa: str) -> tuple[str, ...]:
    try:
        return VOWEL_FEATURES if A.features(ipa)["type"] == "vowel" else CONSONANT_FEATURES
    except KeyError:
        return ()


def _group(feature: str, expected_value, v):
    """Group key of a candidate value: ordinal features by direction (-1 / 0 / +1), the others
    by the value itself."""
    if feature in ORDINAL:
        order = ORDINAL[feature]
        if v not in order or expected_value not in order:
            return None
        d = order.index(v) - order.index(expected_value)
        return 0 if d == 0 else (1 if d > 0 else -1)
    return v


def heard_evidence(names: list[str], L: np.ndarray, n_alt: int, alt_w: list[float], lang: str) -> dict | None:
    """Best other sound of one table row (names[0] expected, then n_alt accepted alternatives,
    then the other sounds of the language). None when there is no competitor."""
    L = np.asarray(L, dtype=np.float64)
    own = {canon(lang, nm) for nm in names[:1 + n_alt]}
    best: dict[str, tuple[float, str]] = {}
    for k in range(1 + n_alt, len(names)):
        c = canon(lang, names[k])
        if c in own:
            continue
        if c not in best or L[k] > best[c][0]:
            best[c] = (float(L[k]), names[k])
    if not best:
        return None
    order = sorted(best.values(), key=lambda t: -t[0])
    e_side = float(np.logaddexp.reduce([L[0]] + [L[1 + k] + alt_w[k] for k in range(n_alt)]))
    out = {"heard": order[0][1], "m_exp": order[0][0] - e_side,
           "m_next": (order[0][0] - order[1][0]) if len(order) > 1 else NO_NEXT,
           "next": order[1][1] if len(order) > 1 else None}
    return out


def feature_evidence(names: list[str], L: np.ndarray, n_alt: int, alt_w: list[float], lang: str) -> list[dict]:
    """One entry per feature of the expected sound that its accepted alternatives do not already
    change: {feature, expected, heard, direction, margin, via}. `heard` is the value of the best
    candidate in the best group that changes the feature, `via` that candidate, `direction` -1 /
    +1 for the ordinal features (height: +1 = more open; backness: +1 = further back), else None.
    margin > 0: changing the feature explains the audio better than keeping it."""
    L = np.asarray(L, dtype=np.float64)
    exp = names[0]
    out = []
    w = [0.0] + list(alt_w[:n_alt]) + [0.0] * (len(names) - 1 - n_alt)
    for f in feature_names(exp):
        ev = value(exp, f)
        if ev is None and f != "glide":
            continue
        if any(value(a, f) != ev for a in names[1:1 + n_alt]):
            continue
        groups: dict = {}
        for k, nm in enumerate(names):
            g = _group(f, ev, value(nm, f))
            if g is None and f != "glide":
                continue
            s = L[k] + w[k]
            cur = groups.get(g)
            if cur is None:
                groups[g] = [s, s, nm]                 # log-sum, best member's score, best member
            else:
                cur[0] = np.logaddexp(cur[0], s)
                if s > cur[1]:
                    cur[1], cur[2] = s, nm
        same_key = 0 if f in ORDINAL else ev
        same = groups.get(same_key)
        others = [(g, v) for g, v in groups.items() if g != same_key]
        if same is None or not others:
            continue
        g, (s, _, via) = max(others, key=lambda t: t[1][0])
        out.append({"feature": f, "expected": ev, "heard": value(via, f), "direction": g if f in ORDINAL else None,
                    "margin": float(s - same[0]), "via": via})
    return out


def claim_right(claim: dict, expected: str, truth: str) -> bool:
    """Does the sound an annotator heard (`truth`) differ from the expected sound in the claimed
    way? Ordinal features: the same direction; place and manner: the same value; the others:
    the value changed."""
    f = claim["feature"]
    ev, tv = value(expected, f), value(truth, f)
    if tv is None and f != "glide":
        return False
    if f in ORDINAL:
        return _group(f, ev, tv) == claim["direction"]
    if f in ("place", "manner"):
        return tv == claim["heard"]
    return tv != ev


# ----------------------------------------------------------------------------- confidence inputs

HINT_FEATURES = CONSONANT_FEATURES + tuple(f for f in VOWEL_FEATURES if f not in CONSONANT_FEATURES)
HEARD_INPUTS = ("m_exp", "m_next", "m_min", "vowel", "agree_span", "agree_greedy")
HINT_INPUTS = (("margin",) + tuple(f"is_{f}" for f in HINT_FEATURES) + tuple(f"margin_{f}" for f in HINT_FEATURES)
               + ("m_exp", "m_next"))


def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi)) if np.isfinite(x) else (hi if x > 0 else lo)


def heard_inputs(he: dict, expected: str, span_cand: str | None, greedy: str | None, lang: str) -> list[float]:
    """Inputs of the exact-sound confidence (HEARD_INPUTS): the two margins, their minimum,
    vowel or consonant, and whether two cruder readings name the same sound: the best sound by
    the span's mean posterior (pronunciada.coach.heard_candidate) and the greedy decode of the
    span."""
    h = canon(lang, he["heard"])
    try:
        vowel = A.features(expected)["type"] == "vowel"
    except KeyError:
        vowel = False
    return [_clip(he["m_exp"], -30, 30), _clip(he["m_next"], 0, 30), _clip(min(he["m_exp"], he["m_next"]), -30, 30),
            float(vowel), float(bool(span_cand) and canon(lang, span_cand) == h),
            float(bool(greedy) and canon(lang, greedy) == h)]


def hint_inputs(claim: dict, he: dict) -> list[float]:
    """Inputs of the mouth-level hint confidence (HINT_INPUTS): the feature's margin, which
    feature it is (own intercept and slope), and the sound-level margins."""
    m = _clip(claim["margin"], -30, 30)
    one = [float(claim["feature"] == f) for f in HINT_FEATURES]
    return [m] + one + [m * o for o in one] + [_clip(he["m_exp"], -30, 30), _clip(he["m_next"], 0, 30)]


def logistic(model: dict, x: list[float]) -> float:
    """P = sigmoid(((x - mean) / scale) . coef + intercept) of a fitted model dict."""
    z = float(((np.asarray(x) - np.asarray(model["mean"])) / np.asarray(model["scale"])) @ np.asarray(model["coef"])
              + model["intercept"])
    return float(1.0 / (1.0 + np.exp(-min(max(z, -60.0), 60.0))))


__all__ = ["heard_evidence", "feature_evidence", "claim_right", "canon", "value", "EQUIV", "heard_inputs",
           "hint_inputs", "logistic", "HEARD_INPUTS", "HINT_INPUTS", "HINT_FEATURES"]
