"""What an app would show, on the held-out learner sets (descriptive; added AFTER the
pre-registered run, so it is not part of any pass rule).

    python -m bench.sound_feedback.as_shown

L2-ARCTIC test and EpaDB test only: there every sound is annotated. (speechocean762 names the
replacing sound only for its worst sounds and leaves "accented" ones unnamed, so most of what is
rightly reported there cannot be checked this way.)
For every sound that result.sound_feedback() reports at a sensitivity (the rating flag) and whose
annotation is known (correct / replaced by a named sound / deleted): which tier the bars choose,
and whether the statement of that tier agrees with the annotator. Two settings of the bars: the
released default (hint 0.9, exact sound 0.8) and 0.8 / 0.8, the setting of the first run. A statement
about a sound the annotator calls correct, or deleted, counts as wrong. Also: the share of
annotated substitutions that are reported at all.
Output: results/tables/sound_feedback_as_shown.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from bench.sound_feedback.fit_feedback import apply, attach
from bench.sound_feedback.learner_eval import SETS
from bench.sound_feedback.rows import cmp, exact, is_sub, learner_rows
from pronunciada import sound_evidence as SE
from pronunciada.sound_feedback import DEFAULT_BARS, params


def main():
    warnings.simplefilter("ignore")
    P = params()
    out = {"protocol": __doc__.split("Output:")[0].strip(), "default_bars": DEFAULT_BARS, "corpora": {}}
    settings = (("default bars", DEFAULT_BARS), ("bars 0.8 / 0.8", {"hint": 0.8, "heard": 0.8}))
    for name, sens, (bname, BARS) in [(n, s, b) for n in SETS if not n.startswith("so762")
                                      for s in ("balanced", "careful") for b in settings]:
        rows = attach(learner_rows(name), name)
        known = [r for r in rows if r["x_heard"] and (r["label"] in ("correct", "del") or is_sub(r))]
        subs = [r for r in known if is_sub(r)]
        shown = [r for r in known if r["old_flag"][sens]]
        e = {"sounds_with_known_annotation": len(known), "substitutions": len(subs),
             "substitutions_reported": float(np.mean([r["old_flag"][sens] for r in subs])),
             "reported_sounds": len(shown),
             "reported_that_are_substitutions": float(np.mean([is_sub(r) for r in shown])),
             "reported_that_are_deletions": float(np.mean([r["label"] == "del" for r in shown])),
             "reported_that_annotators_call_correct": float(np.mean([r["label"] == "correct" for r in shown])),
             "tiers": {}}
        t3, t2, t1 = [], [], []
        for r in shown:
            if r["old_kind"] == "missing":
                continue
            a = apply(P, r)
            if a["heard_conf"] >= BARS["heard"]:
                t3.append((r, exact(r, r["heard"])))
            elif a["hint"] is not None and a["hint_conf"] >= BARS["hint"]:
                t2.append((r, is_sub(r) and SE.claim_right(a["hint"], r["expected"], cmp(r["truth"]))))
            else:
                t1.append((r, is_sub(r) or r["label"] == "del"))
        n = max(len(t3) + len(t2) + len(t1), 1)
        for key, T, what in (("3_exact_sound", t3, "agrees with the annotator's sound"),
                             ("2_hint", t2, "the annotated sound differs in the stated way"),
                             ("1_off_only", t1, "the annotator also marks the sound (replaced or deleted)")):
            e["tiers"][key] = {"n": len(T), "share_of_reported": len(T) / n, "right": float(np.mean([ok for _, ok in T])) if T else None,
                               "meaning_of_right": what,
                               "on_sounds_annotators_call_correct": float(np.mean([r["label"] == "correct" for r, _ in T])) if T else None}
        e["bars"] = BARS
        out["corpora"][f"{name} ({sens}; {bname})"] = e
        print(name, sens, bname, "reported", len(shown), "subs reported", round(e["substitutions_reported"], 3),
              {k: (v["n"], None if v["right"] is None else round(v["right"], 3)) for k, v in e["tiers"].items()})
    Path("results/tables/sound_feedback_as_shown.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
