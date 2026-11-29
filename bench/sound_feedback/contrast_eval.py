"""Strict contrast score on the contrast audit's planted swaps (report only; nothing is fitted).

    python -m bench.sound_feedback.contrast_eval --split validation   # dev
    python -m bench.sound_feedback.contrast_eval --split test         # held-out, once

Same clips, same swap plan and same directions as bench/audit/contrast_audit.py. A swap "said
A, expected B" is scored as contrast(expected = B, against = A) at that position of the native
recording (the edited reference of the audit, alternatives cleared). The native pool of that
direction is every eligible native position that really expects B, scored against A with its
accepted alternatives kept (the positions the audit would swap in the other direction; for the
one-way contrasts, every native position of the expected symbols).

Per direction: hit at the threshold that flags 5 % of the native pool of the same split (the
audit's operating point), hit and native false alarms at the shipped rule prob < 0.5, AUC, and
the audit's own sound hit@5 % for the shown probability.
Output: results/tables/sound_feedback_contrast_<split>.json and a markdown table on stdout.
"""
from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.sound_feedback import dump as D
from bench.sound_feedback.common import expected_side

KINDS = ("sub", "final_dev", "ru_unstressed")


def _margin_named(o, i, expected, against, lpa_ref=None):
    """Margin of a planted swap: the reference demands `expected` (alternatives cleared) at a
    native position whose own sound is `against` (names[0])."""
    names, L = o["names"][i], o["L"][i].astype(np.float64)
    if expected in names:
        return float(L[names.index(expected)] - L[0])
    return np.nan


def rows(lang: str, split: str):
    import bench.audit.contrast_audit as CA
    from bench.audit.contrasts import contrasts_for, sites
    from pronunciada.text import get_g2p

    CA.SPLIT = split
    R = {u: o for u, o in D.load(f"fleurs-{'val' if split == 'validation' else 'test'}-{lang}").items()
         if "error" not in o}
    g2p = get_g2p(lang)
    # the audit's seeded plan, regenerated with today's front-end (identical to the audit's cached
    # plan wherever the front-end has not changed since; `same_plan` records it)
    plan = CA.make_plan(lang, CA.choose(lang, 250), g2p)["plan"]
    cached = CA.cache_dir(lang) / "plan_250.json"
    same_plan = cached.exists() and json.loads(cached.read_text())["plan"] == json.loads(json.dumps(plan))
    err, nat = defaultdict(list), defaultdict(list)
    skipped = defaultdict(int)
    one_way = defaultdict(set)
    for uid, o in R.items():
        for sd in plan.get(uid, []):
            if sd["kind"] not in KINDS:
                skipped[sd["contrast"]] += 1
                continue
            i = sd["index"]
            if o["names"][i][0] != sd["src"]:
                raise RuntimeError(f"{uid}: reference changed at {i}: {o['names'][i][0]} != {sd['src']}")
            m = _margin_named(o, i, sd["dst"], sd["src"])
            if not np.isfinite(m):
                skipped[sd["contrast"]] += 1
                continue
            err[(sd["contrast"], sd["direction"])].append(m)
            if sd["kind"] != "sub":
                one_way[sd["contrast"]].add((sd["src"], sd["dst"]))
    cs = {c.name: c for c in contrasts_for(lang)}
    for uid, o in R.items():
        ref = g2p(o["text"])
        if [p.ipa for p in ref.phones] != o["ipa"]:
            raise RuntimeError(f"{uid}: reference differs from the dump")
        for c in cs.values():
            if c.kind != "sub":
                continue
            for s in sites(ref, c):
                names, L = o["names"][s.index], o["L"][s.index].astype(np.float64)
                if s.dst not in names:
                    continue
                m = expected_side(o, s.index, s.dst) - L[names.index(s.dst)]
                nat[(c.name, "B>A" if s.direction == "A>B" else "A>B")].append(m)
        for cn, pairs in one_way.items():
            by_dst = defaultdict(set)
            for src, dst in pairs:
                by_dst[dst].add(src)
            for i, names in enumerate(o["names"]):
                for src in by_dst.get(names[0], ()):
                    if src in names:
                        L = o["L"][i].astype(np.float64)
                        nat[(cn, "A>B")].append(expected_side(o, i, src) - L[names.index(src)])
    return err, nat, dict(skipped), cs, len(R), same_plan


def analyse(lang: str, split: str, audit: dict) -> dict:
    from bench.metrics import roc_auc
    from pronunciada.contrast import pair_prob

    err, nat, skipped, cs, n_clips, same_plan = rows(lang, split)
    out = {"n_clips": n_clips, "same_plan_as_audit": bool(same_plan), "directions": {}, "not_covered": {
        c.name: c.label for c in cs.values() if c.kind not in KINDS}}
    prob = np.vectorize(lambda m: pair_prob(lang, "", "", m, True))
    A = audit.get("languages", {}).get(lang, {}).get("contrasts", {})
    for (cn, d) in sorted(err):
        c = cs[cn]
        a, b = c.members
        name = f"said {a}, expected {b}" if d == "A>B" else f"said {b}, expected {a}"
        e = np.asarray(err[(cn, d)])
        n = np.asarray(nat.get((cn, d), []))
        r = {"n": int(len(e)), "n_native": int(len(n))}
        if len(n) >= 20:
            t = float(np.percentile(n, 5))
            pe, pn = prob(e), prob(n)
            r.update(hit_at_5pct_native_fa=float(np.mean(e <= t)), threshold_margin=t,
                     hit_at_prob_half=float(np.mean(pe < 0.5)), native_fa_at_prob_half=float(np.mean(pn < 0.5)),
                     auc=float(roc_auc(np.r_[np.ones(len(e)), np.zeros(len(n))], np.r_[-e, -n])),
                     median_prob_error=float(np.median(pe)), median_prob_native=float(np.median(pn)))
        ad = A.get(cn, {}).get("directions", {}).get(name, {})
        r["audit_sound_hit5"] = ad.get("sound_hit5")
        r["audit_raw_auc"] = ad.get("raw_auc")
        r["front_end_accepts"] = ad.get("learner_error_accepted")
        out["directions"][f"{cn}: {name}"] = r
    out["skipped_sites"] = skipped
    return out


def _pct(x):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.0f} %"


def markdown(res: dict) -> str:
    L = []
    for lg, r in res["languages"].items():
        L += [f"\n### {lg} ({r['n_clips']} clips{'' if r['same_plan_as_audit'] else '; swap list regenerated, front-end changed since the audit'})\n",
              "| direction (said / expected) | swaps | native positions | shown probability, hit at 5 % native false alarms (audit) "
              "| contrast score, hit at 5 % native false alarms | contrast score < 0.5: hit | native false alarms | AUC |",
              "|---|---|---|---|---|---|---|---|"]
        for dn, d in r["directions"].items():
            if "auc" not in d:
                L.append(f"| {dn} | {d['n']} | {d['n_native']} | {_pct(d['audit_sound_hit5'])} | too few natives | | | |")
                continue
            L.append(f"| {dn} | {d['n']} | {d['n_native']} | {_pct(d['audit_sound_hit5'])} | {_pct(d['hit_at_5pct_native_fa'])} | "
                     f"{_pct(d['hit_at_prob_half'])} | {100 * d['native_fa_at_prob_half']:.1f} % | {d['auc']:.3f} |")
        if r["not_covered"]:
            L.append(f"\nNot a two-sound contrast, not covered: {', '.join(r['not_covered'].values())}.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=("validation", "test"))
    ap.add_argument("--lang", default="all")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    langs = list(D.LANGS) if a.lang == "all" else a.lang.split(",")
    ap_ = Path("results/tables") / ("contrast_audit.json" if a.split == "validation" else "contrast_audit_test.json")
    audit = json.loads(ap_.read_text()) if ap_.exists() else {}
    res = {"split": a.split, "protocol": __doc__.split("Output:")[0].strip(), "languages": {}}
    for lg in langs:
        res["languages"][lg] = analyse(lg, a.split, audit)
    if set(langs) == set(D.LANGS):
        out = Path("results/tables") / f"sound_feedback_contrast_{a.split}.json"
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print(markdown(res))


if __name__ == "__main__":
    main()
