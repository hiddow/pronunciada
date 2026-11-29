"""Sound-level feedback tiers (pronunciada.sound_evidence / sound_feedback); the extra-sound
evidence that was measured and left out of the package (bench/sound_feedback/extra_sounds.py)."""
import json

import numpy as np
import pytest

from pronunciada import contrast as C
from pronunciada import sound_evidence as SE
from pronunciada import sound_feedback as SF
from pronunciada import tips
from pronunciada.lattice import slots_from_reference
from pronunciada.text.ipa import to_ids
from pronunciada.types import RefPhone, RefSyllable, RefWord, Reference


def _ref(phones, lang="en", alts=None):
    r = Reference(lang, " ".join(phones))
    for i, p in enumerate(phones):
        r.phones.append(RefPhone(p, 0, i, True, list((alts or {}).get(i, []))))
        r.syllables.append(RefSyllable(0, (i, i + 1)))
    r.words.append(RefWord("w", (0, len(phones)), (0, len(phones))))
    return r


def _peaky(seq, frames=3, strength=8.0):
    rows = []
    for s in seq:
        for tid in to_ids(s):
            x = np.zeros(127)
            x[tid] = strength
            rows += [x] * frames
        b = np.zeros(127)
        b[0] = strength
        rows.append(b)
    x = np.array(rows)
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


# ----------------------------------------------------------------------------- evidence (pure)

def test_heard_evidence_names_the_best_other_sound():
    names = ["ɪ", "ə", "i", "ɛ", "u"]                 # expected ɪ, accepted ə, then other sounds
    L = np.array([-20.0, -25.0, -5.0, -9.0, -30.0])
    he = SE.heard_evidence(names, L, 1, [-0.5], "en")
    assert he["heard"] == "i" and he["next"] == "ɛ"
    assert he["m_next"] == pytest.approx(4.0)
    assert he["m_exp"] == pytest.approx(-5.0 - np.logaddexp(-20.0, -25.5))
    # an accepted alternative is never the heard sound; no competitor -> None
    assert SE.heard_evidence(["ɪ", "ə"], np.array([-9.0, -1.0]), 1, [0.0], "en") is None


def test_equivalent_sounds_are_merged():
    """English plain and dark l are one sound for a learner: neither is offered for the other,
    and as competitors they count once (the margin to the runner-up skips the sibling)."""
    assert SE.canon("en", "l̴") == "l" and SE.canon("fr", "l̴") == "l̴"
    assert SE.heard_evidence(["l", "l̴"], np.array([-9.0, -1.0]), 0, [], "en") is None
    he = SE.heard_evidence(["ɹ", "l", "l̴", "w"], np.array([-20.0, -5.0, -5.5, -12.0]), 0, [], "en")
    assert he["heard"] == "l" and he["next"] == "w" and he["m_next"] == pytest.approx(7.0)


def test_feature_evidence_groups_candidates_by_feature_value():
    # expected z; s fits best, then t: voicing changes in both, manner only in t
    names = ["z", "s", "t", "d", "n"]
    L = np.array([-20.0, -4.0, -6.0, -22.0, -30.0])
    fe = {c["feature"]: c for c in SE.feature_evidence(names, L, 0, [], "en")}
    v = fe["voicing"]
    assert v["expected"] == "voiced" and v["heard"] == "voiceless" and v["via"] == "s"
    assert v["margin"] == pytest.approx(np.logaddexp(-4.0, -6.0) - np.logaddexp.reduce([-20.0, -22.0, -30.0]))
    assert fe["manner"]["heard"] == "stop" and fe["manner"]["margin"] < v["margin"]
    assert SE.claim_right(v, "z", "s") and SE.claim_right(v, "z", "t") and not SE.claim_right(v, "z", "d")
    assert SE.claim_right(fe["manner"], "z", "t") and not SE.claim_right(fe["manner"], "z", "s")


def test_vowel_height_and_backness_are_directions():
    names = ["ɪ", "i", "ɛ", "æ", "u"]
    L = np.array([-20.0, -30.0, -6.0, -5.0, -40.0])
    fe = {c["feature"]: c for c in SE.feature_evidence(names, L, 0, [], "en")}
    h = fe["height"]
    assert h["direction"] == 1 and h["heard"] == "near-open" and h["via"] == "æ"      # it sounded more open
    assert SE.claim_right(h, "ɪ", "ɛ") and SE.claim_right(h, "ɪ", "æ") and not SE.claim_right(h, "ɪ", "i")
    t = tips.hint_tip(h, "ɪ", "ship")
    assert t["tip_key"] == "feature.height.close" and "ship" in t["text"] and "/ɪ/" in t["text"]


def test_feature_is_skipped_when_an_accepted_alternative_changes_it():
    names = ["t", "d", "s"]                           # t{d}: voicing is free here
    fe = [c["feature"] for c in SE.feature_evidence(names, np.array([-5.0, -6.0, -9.0]), 1, [-0.3], "en")]
    assert "voicing" not in fe and "manner" in fe


@pytest.mark.parametrize("hint,key", [
    ({"feature": "voicing", "expected": "voiced", "heard": "voiceless", "direction": None}, "feature.voicing.add"),
    ({"feature": "voicing", "expected": "voiceless", "heard": "voiced", "direction": None}, "feature.voicing.remove"),
    ({"feature": "rounded", "expected": True, "heard": False, "direction": None}, "feature.rounded.add"),
    ({"feature": "glide", "expected": True, "heard": False, "direction": None}, "feature.glide.add"),
    ({"feature": "rhotic", "expected": False, "heard": True, "direction": None}, "feature.rhotic.remove"),
    ({"feature": "height", "expected": "close", "heard": "open-mid", "direction": 1}, "feature.height.close"),
    ({"feature": "height", "expected": "open", "heard": "mid", "direction": -1}, "feature.height.open"),
    ({"feature": "backness", "expected": "front", "heard": "back", "direction": 1}, "feature.backness.front"),
    ({"feature": "place", "expected": "dental", "heard": "alveolar", "direction": None}, "hint.place"),
    ({"feature": "manner", "expected": "fricative", "heard": "stop", "direction": None}, "feature.manner.continuant"),
    ({"feature": "lateral", "expected": True, "heard": False, "direction": None}, "feature.lateral.add"),
])
def test_hint_tip_keys(hint, key):
    t = tips.hint_tip(hint, "x", "word")
    assert t["tip_key"] == key and "word" in t["text"] and "{" not in t["text"]


def test_shipped_models_have_the_documented_inputs():
    P = SF.params()
    assert P["heard"]["inputs"] == list(SE.HEARD_INPUTS) and len(P["heard"]["coef"]) == len(SE.HEARD_INPUTS)
    assert P["hint"]["inputs"] == list(SE.HINT_INPUTS) and len(P["hint"]["coef"]) == len(SE.HINT_INPUTS)
    for lang in ("en", "zh", "ja", "es", "fr", "de", "it", "pt", "ru", "ko"):
        g = C.params()["langs"][lang]
        assert 0.5 < g["named"]["slope"] < 1.5 and abs(g["named"]["bias"]) < 0.5


def test_extra_sounds_are_not_in_the_package():
    """Measured and left out of 1.1.6: no module, no bars in the shipped file, no argument."""
    import importlib.util
    import inspect

    assert importlib.util.find_spec("pronunciada.extra_sounds") is None
    assert "extra" not in SF.params()
    assert "extras" not in inspect.signature(SF.sound_feedback).parameters
    assert SF.DEFAULT_BARS == {"hint": 0.9, "heard": 0.8}


def test_tiers_on_synthetic_speech():
    """The audio says "s i t", the reference expects ɪ: the heard sound is i, the hint is the
    vowel's height (it sounded too closed), both with a confidence in [0, 1]; a stronger margin
    never lowers the heard confidence."""
    lp = _peaky(["s", "i", "t"])
    T = C.build_table(lp, _ref(["s", "ɪ", "t"]))
    r = SF.tiers_for(T.names[1], T.L[1], T.n_alt[1], T.alt_w[1], "en", "ɪ", "i", "i")
    assert r["heard"]["ipa"] == "i" and 0.0 <= r["heard"]["confidence"] <= 1.0
    assert r["hint"]["feature"] == "height" and r["hint"]["direction"] == -1
    assert r["contrast"]["against"] == "i" and r["contrast"]["prob"] < 0.1
    weak = SF.tiers_for(T.names[1], T.L[1], T.n_alt[1], T.alt_w[1], "en", "ɪ", "ɛ", "ɛ")
    assert weak["heard"]["confidence"] <= r["heard"]["confidence"]      # the two cruder readings disagree
    # the sound that was said as expected: the contrast score stays high
    ok = SF.tiers_for(T.names[0], T.L[0], T.n_alt[0], T.alt_w[0], "en", "s", "s", "s")
    assert ok["contrast"]["prob"] > 0.9


# ----------------------------------------------------------------------------- extra sounds (bench only)

def test_gap_margins_find_a_planted_extra_sound():
    """The audio says "s t i k" and the reference "s i k": the gap after s holds an extra t."""
    from bench.sound_feedback import extra_sounds as XS

    lp = _peaky(["s", "t", "i", "k"])
    ref = _ref(["s", "i", "k"])
    gaps, m, best = XS.gap_margins(lp, ref)
    assert gaps == [-1, 0, 1, 2]
    k = int(np.argmax(m))
    assert gaps[k] == 0 and best[k] == "t" and m[k] > 5
    assert all(v < 1.0 for j, v in enumerate(m) if j != k)
    # the same audio against its own text: no gap stands out
    _, m2, _ = XS.gap_margins(lp, _ref(["s", "t", "i", "k"]))
    assert m2.max() < 1.0
    P = XS.bars()["en"]
    assert XS.confidence(m[k], P) > 0.5 > XS.confidence(m2.max(), P)
    assert XS.confidence(1.0, P) < XS.confidence(2.0, P)


# ----------------------------------------------------------------------------- on the scorer

@pytest.mark.model
def test_feedback_on_scorer_result_changes_nothing_and_is_json(tts):
    import pronunciada

    sc = pronunciada.Scorer("en", threads=2)
    wav = tts("Look at the sheep on the hill")
    res = sc.score((wav, 16000), "Look at the ship on the hill")
    before = res.to_dict()
    items_before = res.coaching()
    wi = [w.text.lower() for w in res.words].index("ship")
    k = [p.ipa for p in res.words[wi].phones].index("ɪ")
    named = res.contrast(wi, k, against="i")
    assert named["named"] and named["expected"] == "ɪ" and named["against"] == "i" and named["prob"] < 0.5
    opened = res.contrast(wi, k)
    assert not opened["named"] and opened["against"] is not None and 0.0 <= opened["prob"] <= 1.0
    fb = res.sound_feedback(sounds=[(wi, k)])
    json.dumps(fb)
    assert fb["schema_version"] == SF.SCHEMA_VERSION and fb["lang"] == "en"
    assert set(fb) == {"schema_version", "lang", "sensitivity", "bars", "sounds"} and fb["bars"] == SF.DEFAULT_BARS
    e = next(x for x in fb["sounds"] if (x["word_index"], x["phone_index"]) == (wi, k))
    assert e["expected"] == "ɪ" and ("requested" in e["flagged_by"] or "rating" in e["flagged_by"])
    assert e["tier"] in (1, 2, 3) and e["text"]
    everything = res.sound_feedback(sounds=[(wi, k)], bars={"hint": 0.0, "heard": 0.0})
    assert len(everything["sounds"]) == len(fb["sounds"])
    for x, full in zip(fb["sounds"], everything["sounds"]):
        assert set(x) >= {"word", "word_index", "phone_index", "expected", "kind", "flagged_by", "off", "hint",
                          "heard", "contrast", "tier", "tip_key", "text", "prob", "start", "end"}
        assert 0.0 <= x["off"]["confidence"] <= 1.0
        assert (x["word_index"], x["phone_index"]) == (full["word_index"], full["phone_index"])
        if x["kind"] == "missing":
            assert x["hint"] is None and x["heard"] is None and full["hint"] is None and full["heard"] is None
            continue
        # a tier is given only when it clears its bar; with the bars at zero every tier comes back
        assert full["heard"] is not None and full["hint"] is not None
        for t in ("hint", "heard"):
            assert 0.0 <= full[t]["confidence"] <= 1.0
            if full[t]["confidence"] >= fb["bars"][t]:
                assert x[t] == full[t]
            else:
                assert x[t] is None
        assert x["tier"] == (3 if x["heard"] else 2 if x["hint"] else 1)
        assert full["tier"] == 3
    with pytest.raises(TypeError):
        res.sound_feedback(extras=True)
    with pytest.raises(ValueError):
        res.sound_feedback(bars={"extra": 0.5})
    # rating flags are exactly the coaching flags; strict only adds sounds
    rated = {(x["word_index"], x["phone_index"]) for x in fb["sounds"] if "rating" in x["flagged_by"]}
    assert rated == {(it["word_index"], it["phone_index"]) for it in items_before
                     if it["kind"] in ("substitution", "missing") and it.get("gate", {}).get("contrast") is None}
    strict = res.sound_feedback(strict=True)
    assert {(x["word_index"], x["phone_index"]) for x in strict["sounds"]} >= rated
    # nothing was changed by any of it
    assert res.to_dict() == before
    assert res.coaching() == items_before


@pytest.mark.model
def test_the_same_audio_against_its_own_text_passes_the_named_contrast(tts):
    import pronunciada

    sc = pronunciada.Scorer("en", threads=2)
    wav = tts("Look at the sheep on the hill")
    res = sc.score((wav, 16000), "Look at the sheep on the hill")
    wi = [w.text.lower() for w in res.words].index("sheep")
    k = [p.ipa for p in res.words[wi].phones].index("i")
    assert res.contrast(wi, k, against="ɪ")["prob"] > 0.5
    with pytest.raises(ValueError):
        res.contrast(wi, k, against="i")
    with pytest.raises(IndexError):
        res.contrast(99, 0)
    with pytest.raises(ValueError):
        res.sound_feedback(sensitivity="loud")
