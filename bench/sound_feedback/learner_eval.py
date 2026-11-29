"""Held-out check of the "what it sounded like" and mouth-level hint tiers, the strict contrast
score on real learners, and extra sounds (REPORT ONLY; rules in
results/prereg_sound_feedback_2026-11-29.md).

    python -m bench.sound_feedback.learner_eval                 # so762-test, l2arctic-test, epadb-test
    python -m bench.sound_feedback.learner_eval --sets so762-train --out /tmp/dev.json   # code check on practice data

Output: results/tables/sound_feedback_learners.json and a short text summary.
"""
from __future__ import annotations

import argparse
import json
import pickle
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.sound_feedback import dump as D
from bench.sound_feedback.fit_feedback import apply, attach
from bench.sound_feedback.rows import cmp, coverage_curve, exact, is_sub, learner_rows
from pronunciada import sound_evidence as SE

SETS = ("so762-test", "l2arctic-test", "epadb-test")
BARS = (0.9, 0.8, 0.7, 0.5)


def _at_bars(conf, right, n_total):
    conf, right = np.asarray(conf, float), np.asarray(right, bool)
    out = {}
    for b in BARS:
        k = np.isfinite(conf) & (conf >= b)
        out[f"{b}"] = {"n": int(k.sum()), "share_of_substitutions": float(k.sum() / max(n_total, 1)),
                       "right": float(right[k].mean()) if k.any() else None}
    ok = np.isfinite(conf)
    cv = coverage_curve(conf[ok], right[ok], n_total)
    out["coverage_at_accuracy"] = {f"{int(t * 100)}": cv[t][0] for t in (0.9, 0.8, 0.7)}
    return out


def _boot_diff(a, b, groups, n=2000, seed=0):
    """Mean(a) - mean(b) with a speaker bootstrap: (difference, two-sided p)."""
    a, b, groups = np.asarray(a, float), np.asarray(b, float), np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        d.append(a[pick].mean() - b[pick].mean())
    d = np.asarray(d)
    obs = float(a.mean() - b.mean())
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return obs, float(min(p, 1.0))


def old_feature_claims(S):
    """The released feature claims (attribute heads, "balanced") on flagged substitutions."""
    from pronunciada import attr_heads as AH
    from pronunciada import coach as Co
    from pronunciada.coach_attr import claims_for

    mdl = Co.model()
    bars, min_ep = Co.attr_policy(mdl, "en", "balanced")
    agree = bool((mdl.get("attr") or {}).get("agree_with_candidate"))
    heads = AH.shipped()
    given = right = 0
    for r in S:
        if not r["old_flag"]["balanced"] or r["old_kind"] != "substitution" or not r["attr"]:
            continue
        P = {h: dict(zip(heads.heads[h]["classes"], [float(v) for v in r["attr"][h]])) for h in r["attr"]}
        cl = claims_for(P, r["expected"], r["alts"], r["old_heard"]["balanced"], bars, cand=r["old_cand"],
                        eprob=r["error_prob"], min_ep=min_ep, agree=agree)
        if cl:
            given += 1
            right += AH.labels(cmp(r["truth"])).get(cl[0]["feature"]) == cl[0]["heard"]
    return {"share_of_substitutions_with_a_claim": given / max(len(S), 1), "first_claim_right": right / max(given, 1),
            "n": given}


def contrast_on_learners(name, rows):
    """Annotated substitutions E -> C: contrast(E, against=C) < 0.5; the same pairs on sounds
    annotated as correct."""
    from bench.sound_feedback.common import expected_side
    from pronunciada.contrast import pair_prob

    O = D.load(name)

    def margin(r, c):
        o = O[r["utt"]]
        i = r["i"]
        names, L = o["names"][i], o["L"][i].astype(np.float64)
        ks = [k for k in range(1, len(names)) if cmp(names[k]) == cmp(c) and cmp(names[k]) != cmp(names[0])]
        if not ks:
            return np.nan
        k = max(ks, key=lambda q: L[q])
        return expected_side(o, i, names[k]) - L[k]

    subs = [r for r in rows if is_sub(r)]
    pairs = Counter((cmp(r["expected"]), cmp(r["truth"])) for r in subs)
    by_e = defaultdict(set)
    for (e, c) in pairs:
        by_e[e].add(c)
    hit, fa = defaultdict(list), defaultdict(list)
    for r in subs:
        m = margin(r, r["truth"])
        if np.isfinite(m):
            hit[(cmp(r["expected"]), cmp(r["truth"]))].append(pair_prob("en", "", "", m) < 0.5)
    for r in rows:
        if r["label"] != "correct":
            continue
        for c in by_e.get(cmp(r["expected"]), ()):
            m = margin(r, c)
            if np.isfinite(m):
                fa[(cmp(r["expected"]), c)].append(pair_prob("en", "", "", m) < 0.5)
    H = [v for vs in hit.values() for v in vs]
    # correct sounds weighted like the substitutions: mean over pairs weighted by the pair's count
    w = sum(len(hit[k]) for k in hit if k in fa)
    fa_w = sum(len(hit[k]) * np.mean(fa[k]) for k in hit if k in fa) / max(w, 1)
    top = [{"expected": e, "said": c, "n": len(hit[(e, c)]), "flagged": float(np.mean(hit[(e, c)])),
            "correct_sounds": len(fa.get((e, c), [])),
            "correct_flagged": float(np.mean(fa[(e, c)])) if fa.get((e, c)) else None}
           for (e, c), _ in pairs.most_common(15) if hit.get((e, c))]
    return {"substitutions": len(H), "flagged_below_half": float(np.mean(H)) if H else None,
            "correct_sounds_flagged_same_pairs_weighted": float(fa_w), "top_pairs": top}


def extras_eval(name, lang="en", cache=True):
    """Gap margins of every recording of a dump (from the stored posteriors) and the match with
    the annotated added sounds."""
    from pronunciada import extra_sounds as XS
    from pronunciada.sound_feedback import params
    from pronunciada.text import get_g2p

    p = D.out_dir(name) / "gap_margins.pkl"
    if cache and p.exists():
        G = pickle.loads(p.read_bytes())
    else:
        R = D.load(name, lpa=True)
        g2p = get_g2p(lang)
        G = {}
        for uid in sorted(R):
            o = R[uid]
            if "error" in o or "lpa" not in o:
                continue
            ref = g2p(o["text"])
            if [q.ipa for q in ref.phones] != o["ipa"]:
                continue
            gaps, m, best = XS.gap_margins(o["lpa"].astype(np.float32), ref)
            G[uid] = {"m": m.astype(np.float32), "best": best}
        p.write_bytes(pickle.dumps(G))
    P = params()["extra"]["langs"][lang]
    R = D.load(name)
    out = {"recordings": len(G)}
    n_ann = found = n_items = at_ann = named = named_n = 0
    for uid, g in G.items():
        o = R[uid]
        conf = np.array([XS.confidence(v, P) if np.isfinite(v) else 0.0 for v in g["m"]])
        items = [k - 1 for k in np.flatnonzero(conf >= P["bar"])]          # gap index g (after sound g)
        # an added sound without a name is a placeholder of the EpaDB files (("0", "0") rows), not a sound
        ann = [(a, s) for a, s in (o.get("labels", {}).get("ins") or []) if a != -2 and s]
        n_ann += len(ann)
        n_items += len(items)
        for a, s in ann:
            near = [it for it in items if abs(it - a) <= 1]
            found += bool(near)
            if near and s:
                named_n += 1
                named += any(cmp(g["best"][it + 1]) == cmp(s) for it in near)
        at_ann += sum(any(abs(it - a) <= 1 for a, _ in ann) for it in items)
    n_gaps = sum(len(g["m"]) for g in G.values())
    out.update(annotated_added_sounds=n_ann, found=found / max(n_ann, 1), our_items=n_items,
               items_per_100_gaps=100 * n_items / max(n_gaps, 1),
               our_items_at_an_annotated_one=at_ann / max(n_items, 1),
               named_sound_right_when_found=named / max(named_n, 1), named_n=named_n)
    return out, G


def fold_eval(name, G, lang="en"):
    """speechocean762: the released coaching score against the expert marks, as released and with
    the two sounds next to every reported extra raised to the top score."""
    from bench.metrics import roc_auc
    from pronunciada import extra_sounds as XS
    from pronunciada.sound_feedback import params

    P = params()["extra"]["langs"][lang]
    R = D.load(name)
    y2, ym, s0, s1, flag = [], [], [], [], []
    n_ex = 0
    for uid, g in G.items():
        o = R[uid]
        lab = o["labels"]
        ep = o["error_prob"].astype(float)
        f = ep.copy()
        conf = np.array([XS.confidence(v, P) if np.isfinite(v) else 0.0 for v in g["m"]])
        for k in np.flatnonzero(conf >= P["bar"]):
            a = k - 1
            n_ex += 1
            for i in (a, a + 1):
                if 0 <= i < len(f):
                    f[i] = 1.0
        for i in range(len(ep)):
            if lab["label"][i] is None or not np.isfinite(lab["acc"][i]):
                continue
            y2.append(lab["acc"][i] < 2)
            ym.append(lab["label"][i] in ("sub", "del", "unk"))
            s0.append(ep[i])
            s1.append(f[i])
            flag.append(bool(o["old"]["balanced"]["flag"][i]))
    y2, ym, s0, s1, flag = map(np.asarray, (y2, ym, s0, s1, flag))
    out = {"sounds": int(len(y2)), "reported_extras": n_ex}
    for nm, y in (("scored_below_2", y2), ("listed_mispronunciation", ym)):
        fpr = float(flag[~y].mean())                  # the "balanced" setting's false-alarm rate
        e = {"errors": int(y.sum()), "false_alarm_rate_of_balanced": fpr}
        for key, s in (("as_released", s0), ("extras_folded_into_neighbours", s1)):
            # errors caught at exactly that false-alarm rate, read off the ROC curve (the folded
            # score has many ties at the top; a tie is split in proportion)
            from sklearn.metrics import roc_curve

            fp, tp, _ = roc_curve(y.astype(int), s)
            e[key] = {"auc": float(roc_auc(y.astype(int), s)),
                      "errors_caught_at_that_rate": int(round(float(np.interp(fpr, fp, tp)) * int(y.sum())))}
        out[nm] = e
    return out


def evaluate(name):
    rows = attach(learner_rows(name), name)
    S = [r for r in rows if is_sub(r) and r["x_heard"]]
    from pronunciada.sound_feedback import params

    P = params()
    res = [apply(P, r) for r in S]
    spk = [r["spk"] for r in S]
    new = np.array([o["heard_right"] for o in res])
    old = np.array([exact(r, r["old_cand"]) for r in S])
    named = [r for r in S if r["old_flag"]["balanced"] and r["old_heard"]["balanced"]]
    d, p = _boot_diff(new, old, spk)
    hc = np.array([o["heard_conf"] for o in res])
    tc = np.array([o["hint_conf"] for o in res])
    tr = np.array([o["hint_right"] for o in res])
    low = hc < 0.8
    out = {"recordings": len({r["utt"] for r in rows}), "speakers": len(set(spk)), "substitutions": len(S),
           "heard": {"right_when_always_named": float(new.mean()),
                     "released_candidate_right": float(old.mean()),
                     "difference": d, "p_speaker_bootstrap": p,
                     "released_coaching_balanced": {"named_share": len(named) / max(len(S), 1),
                                                    "right_among_named": float(np.mean(
                                                        [exact(r, r["old_heard"]["balanced"]) for r in named])) if named else None},
                     "by_class": {k: {"n": int(m.sum()), "right": float(new[m].mean())} for k, m in
                                  (("vowels", np.array([r["vowel"] for r in S])),
                                   ("consonants", ~np.array([r["vowel"] for r in S]))) if m.any()},
                     "at_confidence": _at_bars(hc, new, len(S))},
           "hint": {"right_when_always_given": float(tr.mean()), "at_confidence": _at_bars(tc, tr, len(S)),
                    "where_exact_sound_below_0.8": {"n": int(low.sum()), "right_when_always_given": float(tr[low].mean()),
                                                    "at_confidence": _at_bars(tc[low], tr[low], int(low.sum()))},
                    "where_exact_sound_is_wrong": {"n": int((~new).sum()), "right": float(tr[~new].mean())},
                    "by_feature": {f: {"n": int(sum(o["hint"]["feature"] == f for o in res if o["hint"])),
                                       "right": float(np.mean([o["hint_right"] for o in res if o["hint"] and o["hint"]["feature"] == f]))}
                                   for f in sorted({o["hint"]["feature"] for o in res if o["hint"]})},
                    "released_feature_claims_balanced": old_feature_claims(S)},
           "contrast": contrast_on_learners(name, rows)}
    out["_raw"] = {"heard_conf": hc, "heard_right": new, "hint_conf": tc, "hint_right": tr, "spk": spk}
    return out


def pooled(res: dict) -> dict:
    hc = np.concatenate([r["_raw"]["heard_conf"] for r in res.values()])
    hr = np.concatenate([r["_raw"]["heard_right"] for r in res.values()])
    tc = np.concatenate([r["_raw"]["hint_conf"] for r in res.values()])
    tr = np.concatenate([r["_raw"]["hint_right"] for r in res.values()])
    n = len(hc)
    out = {"substitutions": n, "heard": {"right_when_always_named": float(hr.mean()), "at_confidence": _at_bars(hc, hr, n)},
           "hint": {"right_when_always_given": float(tr.mean()), "at_confidence": _at_bars(tc, tr, n)}}
    h9, h8 = out["heard"]["at_confidence"]["0.9"], out["heard"]["at_confidence"]["0.8"]
    t9, t8 = out["hint"]["at_confidence"]["0.9"], out["hint"]["at_confidence"]["0.8"]
    ok = lambda e, v: None if e["n"] < 30 else bool(e["right"] >= v)  # noqa: E731
    out["pass"] = {"heard_b_conf_0.8_right_at_least_0.75": ok(h8, 0.75), "heard_b_conf_0.9_right_at_least_0.85": ok(h9, 0.85),
                   "hint_conf_0.9_right_at_least_0.85": ok(t9, 0.85),
                   "hint_conf_0.9_covers_at_least_0.25": bool(t9["share_of_substitutions"] >= 0.25),
                   "hint_conf_0.8_right_at_least_0.75": ok(t8, 0.75),
                   "heard_a_at_least_released_in_each_corpus": bool(all(
                       r["heard"]["right_when_always_named"] >= r["heard"]["released_candidate_right"] for r in res.values()))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--out", default="results/tables/sound_feedback_learners.json")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    res = {}
    for name in a.sets.split(","):
        res[name] = evaluate(name)
        ex, G = extras_eval(name)
        res[name]["extras"] = ex
        if name.startswith("so762"):
            res[name]["extras_folding"] = fold_eval(name, G)
        print(name, "done", flush=True)
    out = {"corpora": res, "pooled": pooled(res)}
    for r in res.values():
        r.pop("_raw")
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out["pooled"], indent=1, default=float))
    for name, r in res.items():
        print(name, json.dumps({k: r[k] for k in ("substitutions", "extras")}, default=float))
        if "extras_folding" in r:
            print(json.dumps(r["extras_folding"], indent=1, default=float))


if __name__ == "__main__":
    main()
