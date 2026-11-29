"""Isolated short English words: does the strict contrast score still work on a lone word, and
does a native "carrier" recording played first (as for French, pronunciada.audio.CARRIER_LANGS)
help? PRACTICE DATA ONLY (FLEURS en TRAIN); a finding, nothing is switched on.

    python -m bench.sound_feedback.isolated_words run [--words 500]
    python -m bench.sound_feedback.isolated_words report      # -> results/tables/sound_feedback_isolated_words.json

Words: from the 400 FLEURS en train recordings of the dump, words of 2-6 sounds lasting 0.2-0.8 s
that contain a member of one of the audit's English contrasts, cut at the aligned word boundaries
(+-50 ms, 10 ms fades), at most 2 per recording, seeded choice. A word is used only when the
front-end gives the lone word the same sounds as in its sentence.
Carriers (experiment only, not shipped): the first 1.4-1.7 s, cut at a word end, of six FLEURS en
train recordings that are NOT among the 400 (the French recipe of docs/LICENSING.md).
Conditions: "sentence" (the same positions inside the full sentence, from the dump), "word" (the
lone word, default settings), "word+carrier" (PRONUNCIADA_CARRIER = the six carriers).
Per position: the named contrast margin of the native sound against its partner (false-alarm
pool) and of the swapped reference (the audit's planted error); and, for the shown probability,
the sound's prob on the native and on the swapped reference.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import warnings
import zlib
from pathlib import Path

import numpy as np

from bench.sound_feedback import dump as D

LANG = "en"
PAD_S, FADE_S = 0.05, 0.01
OUT = Path("results/tables/sound_feedback_isolated_words.json")


def work_dir():
    d = D.out_dir("isolated-words-en")
    return d


def t_of(frame):
    return frame * 0.02 + 0.03


def cut(wav, a, b, sr=16000):
    i0, i1 = max(int((a - PAD_S) * sr), 0), min(int((b + PAD_S) * sr), len(wav))
    x = wav[i0:i1].astype(np.float32).copy()
    k = int(FADE_S * sr)
    if len(x) > 2 * k:
        r = np.linspace(0, 1, k, dtype=np.float32)
        x[:k] *= r
        x[-k:] *= r[::-1]
    return x


def make_carriers(sc, used: set) -> Path:
    from bench.data import load
    from pronunciada.audio import EDGE_FRAME, load_audio

    p = work_dir() / "carriers_en.npz"
    if p.exists():
        return p
    out = {}
    for rec in sorted(load("fleurs", split="train", lang=LANG), key=lambda r: r["id"]):
        if rec["id"] in used or len(out) >= 6:
            continue
        res = sc.score(rec["audio"], rec["text"])
        ends = [w.end for w in res.words]
        ok = [e for k, e in enumerate(ends) if 1.4 <= e + 0.04 <= 1.7 and all(w.prob >= 0.8 for w in res.words[:k + 1])]
        if not ok:
            continue
        wav = load_audio(rec["audio"])
        x = wav[:int((ok[0] + 0.04) * 16000)]
        x = x[:len(x) // EDGE_FRAME * EDGE_FRAME]
        x = x / max(float(np.abs(x).max()), 1e-6) * 0.5
        out[f"c{len(out)}"] = (x * 32767).astype(np.int16)
        print("carrier", rec["id"], round(len(x) / 16000, 2), "s", [w.text for w in res.words if w.end <= ok[0]], flush=True)
    np.savez(p, **out)
    return p


def choose_words(R: dict, n_words: int) -> list[dict]:
    from bench.audit.contrasts import contrasts_for, sites
    from pronunciada.text import get_g2p

    g2p = get_g2p(LANG)
    cs = [c for c in contrasts_for(LANG) if c.kind == "sub"]
    pool = []
    for uid in sorted(R):
        o = R[uid]
        if "error" in o:
            continue
        ref = g2p(o["text"])
        if [p.ipa for p in ref.phones] != o["ipa"]:
            continue
        by_word: dict[int, list] = {}
        for c in cs:
            for s in sites(ref, c):
                by_word.setdefault(ref.phones[s.index].word, []).append(s)
        rng = np.random.default_rng(zlib.crc32(uid.encode()))
        words = list(by_word)
        rng.shuffle(words)
        k = 0
        for wi in words:
            p0, p1 = ref.words[wi].phones
            a, b = t_of(o["start"][p0]), t_of(o["end"][p1 - 1])
            if not (2 <= p1 - p0 <= 6 and 0.2 <= b - a <= 0.8) or (o["alt_index"][p0:p1] < 0).any():
                continue
            text = ref.words[wi].text
            lone = g2p(text)
            if [p.ipa for p in lone.phones] != o["ipa"][p0:p1]:
                continue
            pool.append({"utt": uid, "word": int(wi), "text": text, "p0": int(p0), "p1": int(p1), "a": float(a),
                         "b": float(b), "sites": [(s.contrast, s.direction, int(s.index - p0), s.src, s.dst)
                                                  for s in by_word[wi]]})
            k += 1
            if k >= 2:
                break
    rng = np.random.default_rng(0)
    idx = sorted(rng.choice(len(pool), min(n_words, len(pool)), replace=False))
    return [pool[i] for i in idx]


def step_run(n_words: int):
    warnings.simplefilter("ignore")
    from bench.data import load
    from pronunciada import contrast as C
    from pronunciada.audio import load_audio
    from pronunciada.scorer import Scorer
    from pronunciada.text import get_g2p
    from pronunciada.types import RefPhone

    out = work_dir() / f"rows_{n_words}.pkl"
    if out.exists():
        return
    R = D.load(f"fleurs-train-{LANG}")
    sc = Scorer(LANG, threads=2)
    car = make_carriers(sc, set(R))
    items = choose_words(R, n_words)
    recs = {r["id"]: r for r in load("fleurs", split="train", lang=LANG)}
    g2p = get_g2p(LANG)
    rows = []
    for n, it in enumerate(items):
        o = R[it["utt"]]
        wav = load_audio(recs[it["utt"]]["audio"])
        x = cut(wav, it["a"], it["b"])
        for cond in ("word", "word+carrier"):
            if cond == "word":
                os.environ["PRONUNCIADA_CARRIER"] = "0"
            else:
                os.environ["PRONUNCIADA_CARRIER"] = str(car)
            ref = g2p(it["text"])
            sc._lp_cache.clear()  # noqa: SLF001  (the scorer keys its cached hearing by the audio alone)
            try:
                res = sc.score((x, 16000), ref)
            except Exception as e:  # noqa: BLE001
                rows.append({**it, "cond": cond, "error": str(e)})
                continue
            T = C.table(res)
            probs = [p.prob for p in res.words[0].phones]
            n_car = len(sc._carriers(x))  # noqa: SLF001
            for (cn, d, k, src, dst) in it["sites"]:
                if dst not in T.names[k]:
                    continue
                r = {"utt": it["utt"], "text": it["text"], "cond": cond, "contrast": cn, "direction": d,
                     "src": src, "dst": dst, "n_sounds": len(probs), "dur": it["b"] - it["a"],
                     "m_native": float(T.expected_side(k, dst) - T.L[k][T.index(k, dst)]),
                     "m_swap": float(T.L[k][T.index(k, dst)] - T.L[k][0]), "prob_native": float(probs[k]),
                     "word_prob_native": float(res.words[0].prob), "all_probs": probs, "carriers": n_car}
                ref2 = g2p(it["text"])
                q = ref2.phones[k]
                ref2.phones[k] = RefPhone(dst, q.word, q.syllable, q.is_nucleus, [])
                try:
                    r2 = sc.score((x, 16000), ref2)
                    r["prob_swap"] = float(r2.words[0].phones[k].prob)
                    r["word_prob_swap"] = float(r2.words[0].prob)
                except Exception:  # noqa: BLE001
                    r["prob_swap"] = float("nan")
                rows.append(r)
            if cond == "word":           # the same positions inside the full sentence (from the dump)
                for (cn, d, k, src, dst) in it["sites"]:
                    i = it["p0"] + k
                    names, L = o["names"][i], o["L"][i].astype(np.float64)
                    if dst not in names:
                        continue
                    from bench.sound_feedback.common import expected_side

                    rows.append({"utt": it["utt"], "text": it["text"], "cond": "sentence", "contrast": cn,
                                 "direction": d, "src": src, "dst": dst,
                                 "m_native": float(expected_side(o, i, dst) - L[names.index(dst)]),
                                 "m_swap": float(L[names.index(dst)] - L[0]), "prob_native": float(o["prob"][i])})
        if (n + 1) % 50 == 0:
            print(n + 1, len(items), flush=True)
    os.environ.pop("PRONUNCIADA_CARRIER", None)
    out.write_bytes(pickle.dumps(rows))


def step_report(n_words: int):
    from bench.metrics import roc_auc
    from pronunciada.contrast import pair_prob

    rows = [r for r in pickle.loads((work_dir() / f"rows_{n_words}.pkl").read_bytes()) if "error" not in r]
    res = {"protocol": __doc__.split("Per position")[0].strip(), "conditions": {}}
    pp = np.vectorize(lambda m: pair_prob(LANG, "", "", m, True))
    weak = {("tense_lax", "B>A"), ("th_s", "A>B"), ("dh_z", "A>B")}   # native lax / θ / ð positions: the swap is the weak direction
    for cond in ("sentence", "word", "word+carrier"):
        X = [r for r in rows if r["cond"] == cond]
        mn, ms = np.array([r["m_native"] for r in X]), np.array([r["m_swap"] for r in X])
        e = {"positions": len(X), "words": len({(r["utt"], r["text"]) for r in X}),
             "share_scored_with_carriers": float(np.mean([r.get("carriers", 0) > 0 for r in X])),
             "contrast_native_false_alarms_at_half": float(np.mean(pp(mn) < 0.5)),
             "contrast_hit_at_half": float(np.mean(pp(ms) < 0.5)),
             "contrast_hit_at_5pct_native_fa": float(np.mean(ms <= np.percentile(mn, 5))),
             "contrast_auc": float(roc_auc(np.r_[np.ones(len(ms)), np.zeros(len(mn))], np.r_[-ms, -mn]))}
        if cond != "sentence":
            allp = np.concatenate([r["all_probs"] for r in X])
            ps = np.array([r["prob_swap"] for r in X])
            pn = np.array([r["prob_native"] for r in X])
            ok = np.isfinite(ps)
            t = float(np.percentile(allp, 5))
            e.update(shown_prob_threshold_5pct_native=t, shown_prob_hit_at_5pct_native_fa=float(np.mean(ps[ok] <= t)),
                     shown_prob_hit_below_half=float(np.mean(ps[ok] < 0.5)),
                     shown_prob_native_below_half=float(np.mean(pn < 0.5)),
                     word_prob_native_median=float(np.median([r["word_prob_native"] for r in X])))
        by = {}
        for r in X:
            # the planted error at a native position of `src` is "said src, expected dst"
            by.setdefault(f"{r['contrast']}: said {r['src']}, expected {r['dst']}", []).append(r)
        e["by_pair"] = {k: {"n": len(v), "hit_at_half": float(np.mean(pp(np.array([r["m_swap"] for r in v])) < 0.5)),
                            "native_fa_at_half": float(np.mean(pp(np.array([r["m_native"] for r in v])) < 0.5))}
                        for k, v in sorted(by.items()) if len(v) >= 15}
        res["conditions"][cond] = e
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for c, e in res["conditions"].items():
        print(c, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k != "by_pair"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--words", type=int, default=500)
    a = ap.parse_args()
    (step_run if a.cmd == "run" else step_report)(a.words)


if __name__ == "__main__":
    main()
