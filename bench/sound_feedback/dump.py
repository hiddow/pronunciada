"""Score clips through the public Scorer and keep, per sound, everything the sound-feedback work
reads: the candidate table of pronunciada.contrast, the existing evidence and coaching outputs,
and (learner sets) the annotators' labels aligned to our sounds.

    python -m bench.sound_feedback.dump --set fleurs-train --lang en,zh --n 400 [--workers 3]
    python -m bench.sound_feedback.dump --set fleurs-val   --lang all      # the audit's 250 clips
    python -m bench.sound_feedback.dump --set fleurs-test  --lang all      # the audit's held-out clips
    python -m bench.sound_feedback.dump --set so762-train | so762-test | l2arctic-test | epadb-test

Output: $PRONUNCIADA_CACHE/bench/sound_feedback/<tag>/<set>[-<lang>]/chunk_<k>.pkl (+ .lpa.npz with
the adapted log-posteriors as float16), resumable. PRONUNCIADA_SF_TAG names the run (default
"base"); nothing is fitted here. Evaluation-only sets (L2-ARCTIC, EpaDB) are only ever dumped
for their test split.
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from pathlib import Path

import numpy as np

LANGS = ("en", "zh", "ja", "es", "fr", "de", "it", "pt", "ru", "ko")
CHUNK = 50
FOLD = {"ʌ": "ə", "ə˞": "ɜ˞", "ɒ": "ɑ"}       # English vowel conventions of the front-end
TAB = ("comp_tok", "log_ratio_comp", "can_mean", "comp_mean", "peak_post", "blank_mean", "z_llr_sub")
_SC: dict = {}


def out_dir(name: str) -> Path:
    from bench.data.common import cache_root

    d = cache_root() / "bench" / "sound_feedback" / os.environ.get("PRONUNCIADA_SF_TAG", "base") / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def fold(p):
    return FOLD.get(p, p) if p else p


def records(set_: str, lang: str, n: int) -> list[dict]:
    from bench.data import load

    if set_ == "fleurs-train":
        recs = sorted(load("fleurs", split="train", lang=lang), key=lambda r: r["id"])
        rng = np.random.default_rng(0)
        return [recs[i] for i in sorted(rng.choice(len(recs), min(n, len(recs)), replace=False))]
    if set_ in ("fleurs-val", "fleurs-test"):
        import bench.audit.contrast_audit as CA

        CA.SPLIT = "validation" if set_ == "fleurs-val" else "test"
        return CA.choose(lang, 250)
    ds, split = set_.rsplit("-", 1)
    ds = {"so762": "speechocean762"}.get(ds, ds)
    if ds in ("l2arctic", "epadb") and split != "test":
        raise SystemExit(f"{ds} is evaluation-only: test split only")
    return load(ds, split=split)


def _scorer(lang):
    if lang not in _SC:
        import gc
        import warnings

        warnings.simplefilter("ignore")
        from pronunciada.scorer import Scorer

        _SC.clear()                # one scorer per worker: ten of them at once filled the swap
        gc.collect()
        _SC[lang] = Scorer(lang, threads=int(os.environ.get("SF_THREADS", "2")))
    return _SC[lang]


def labels_for(set_: str, rec: dict, ref) -> dict:
    """Annotators' labels on our sounds: label (correct / sub / del / unk / None = unmatched),
    truth (the sound they heard, our symbols, folded; "" deleted; None unknown), acc (so762 0-2),
    ins [(our sound index before the extra sound or -1, the extra sound)] (L2-ARCTIC)."""
    from bench.pipeline.labels import align_reference, arpa_to_ours

    n = len(ref.phones)
    out = {"label": [None] * n, "truth": [None] * n, "acc": np.full(n, np.nan), "ins": [],
           "speaker": rec.get("speaker")}
    if set_.startswith("so762"):
        W = rec["labels"]["words"]
        o2t, _ = align_reference(ref, [w["text"] for w in W], [[arpa_to_ours(p) for p in w["phones"]] for w in W])
        mis = {(j, m["index"]): m["pronounced_phone"] for j, w in enumerate(W) for m in w["mispronunciations"]}
        for i, (j, k) in o2t.items():
            out["acc"][i] = W[j]["phones_accuracy"][k]
            pp = mis.get((j, k))
            if pp is None:
                out["label"][i] = "correct" if out["acc"][i] >= 2 else "accented"
                out["truth"][i] = fold(ref.phones[i].ipa) if out["acc"][i] >= 2 else None
            elif pp == "<DEL>":
                out["label"][i], out["truth"][i] = "del", ""
            elif pp == "<unk>":
                out["label"][i] = "unk"
            else:
                out["label"][i] = "sub"
                out["truth"][i] = fold(arpa_to_ours(pp.replace("*", "")))
                out.setdefault("starred", {})[i] = "*" in pp
        return out
    from bench.eval_english import _their_entries

    ds = set_.rsplit("-", 1)[0]
    ents = _their_entries(rec, ds)
    raw = [p for p in rec["labels"]["phones"] if (p["error"] != "a" if ds == "l2arctic" else p["ref"] != "0")]
    if ds == "l2arctic":
        words = [w["text"] for w in rec["labels"]["words"]]
        tp = [[e["ph"] for e in ents if e["word"] == j] for j in range(len(words))]
        pos: dict = {}
        for k, e in enumerate(ents):
            pos.setdefault(e["word"], []).append(k)
        o2t, _ = align_reference(ref, words, tp)
        t2o = {pos[j][q]: i for i, (j, q) in o2t.items() if j in pos and q < len(pos[j])}
        k = -1
        for p in rec["labels"]["phones"]:                 # extra sounds: after the previous entry
            if p["error"] == "a":
                out["ins"].append((t2o.get(k, -2) if k >= 0 else -1, fold(arpa_to_ours(p["perceived"]))))
            else:
                k += 1
    else:
        o2t, _ = align_reference(ref, None, [[e["ph"] for e in ents]])
        t2o = {q: i for i, (_, q) in o2t.items()}
        k = -1
        for p in rec["labels"]["phones"]:
            if p["ref"] == "0":
                if p["annotated"] != "0":          # ("0", "0") is an alignment placeholder, not an added sound
                    out["ins"].append((t2o.get(k, -2) if k >= 0 else -1, fold(arpa_to_ours(p["annotated"]))))
            else:
                k += 1
    for k, e in enumerate(ents):
        if k not in t2o:
            continue
        i = t2o[k]
        out["label"][i] = e["label"]
        if e["label"] == "sub":
            out["truth"][i] = fold(arpa_to_ours(raw[k]["perceived"] if ds == "l2arctic" else raw[k]["annotated"]))
        elif e["label"] == "del":
            out["truth"][i] = ""
        elif e["label"] == "correct":
            out["truth"][i] = fold(ref.phones[i].ipa)
    return out


def summarize(res, lang: str) -> tuple[dict, np.ndarray]:
    from pronunciada import attr_heads as AH
    from pronunciada import coach as Co
    from pronunciada import contrast as C
    from pronunciada.align import score_reference
    from pronunciada.coach_attr import sound_vectors

    c = res._pronunciada  # noqa: SLF001
    ref, ev, tab, lpa = c["ref"], c["ev"], c["tab"], c["lpa"]
    n = len(ref.phones)
    T = C.table(res)
    X = Co.sound_inputs(res, heard=True)
    mdl = Co.model()
    D = {s: Co.decide(X, lang, s, mdl) for s in Co.SENSITIVITIES}
    flat = [p for w in res.words for p in w.phones]
    out = {"lang": lang, "text": res.text, "T": int(lpa.shape[0]), "dur": float(c.get("dur") or 0.0),
           "ipa": [p.ipa for p in ref.phones], "alts": [list(p.alts) for p in ref.phones],
           "word": np.array([p.word for p in ref.phones]), "k": np.asarray(X["k"]),
           "nucleus": np.array([p.is_nucleus for p in ref.phones]),
           "stress": [ref.syllables[p.syllable].stress for p in ref.phones],
           "first_in_syl": np.asarray(X["first_in_syl"]),
           "names": T.names, "L": [np.asarray(v, np.float32) for v in T.L], "n_alt": T.n_alt, "alt_w": T.alt_w,
           "L_can": float(ev.L_can),
           "prob": np.array([p.prob for p in flat], np.float32), "api_heard": [p.heard for p in flat],
           "slot_heard": [s.heard for s in ev.slots], "alt_index": np.array([s.alt_index for s in ev.slots]),
           "start": np.array([s.start_frame for s in ev.slots]), "end": np.array([s.end_frame for s in ev.slots]),
           "llr_sub": np.asarray(tab["llr_sub"], np.float32), "llr_del": np.asarray(tab["llr_del"], np.float32),
           "word_text": [w.text for w in res.words], "word_prob": np.array([w.prob for w in res.words], np.float32),
           "word_phones": [tuple(w.phones) for w in ref.words], "sent_prob": float(res.prob),
           "cand": list(X["cand"]), "lh": np.asarray(X["lh"], np.float32), "le": np.asarray(X["le"], np.float32),
           "error_prob": np.asarray(D["balanced"]["error_prob"], np.float32),
           "missing_prob": None if D["balanced"]["missing_prob"] is None else np.asarray(D["balanced"]["missing_prob"], np.float32),
           "old": {s: {"flag": np.asarray(d["flag"]), "kind": d["kind"], "heard": d["heard"]} for s, d in D.items()},
           "free": [(t, int(a), int(b)) for t, a, b in ev.free_tokens]}
    for k in TAB:
        v = tab[k]
        out[k] = list(v) if k == "comp_tok" else np.asarray(v, np.float32)
    try:
        ins = score_reference(lpa, ref, insertion=True).llr_ins
        out["llr_ins"] = None if ins is None else np.asarray(ins, np.float32)
    except Exception:  # noqa: BLE001
        out["llr_ins"] = None
    heads = AH.shipped()
    vc = sound_vectors(res) if heads is not None else None
    if vc is not None and n:
        P = heads.predict(vc[0], range(n), vc[1])
        out["attr"] = {h: np.array([[p[h].get(cl, 0.0) for cl in m["classes"]] for p in P], np.float16)
                       for h, m in heads.heads.items()}
        out["attr_classes"] = {h: m["classes"] for h, m in heads.heads.items()}
    return out, np.asarray(lpa, np.float16)


def _job(a):
    set_, lang, n, k0 = a
    name = set_ if set_.startswith(("so762", "l2arctic", "epadb")) else f"{set_}-{lang}"
    d = out_dir(name)
    p = d / f"chunk_{k0:05d}.pkl"
    if p.exists():
        return name, k0, 0
    recs = records(set_, lang, n)[k0:k0 + CHUNK]
    sc = _scorer(lang)
    rows, lps = {}, {}

    def one(rec, audio):
        try:
            res = sc.score(audio, rec["text"])
            o, lp = summarize(res, lang)
        except Exception as e:  # noqa: BLE001
            rows[rec["id"]] = {"error": f"{type(e).__name__}: {e}"}
            return
        if not set_.startswith("fleurs"):
            try:
                o["labels"] = labels_for(set_, rec, res._pronunciada["ref"])  # noqa: SLF001
            except Exception as e:  # noqa: BLE001
                o["labels_error"] = f"{type(e).__name__}: {e}"
        rows[rec["id"]], lps[rec["id"]] = o, lp

    if recs and str(recs[0]["audio"]).startswith("parquet:"):
        from bench.pipeline.common import iter_parquet_audio

        by = {int(r["audio"].split(":")[2]): r for r in recs}
        for i, wav in iter_parquet_audio(recs[0]["audio"].split(":")[1], set(by)):
            one(by[i], (wav, 16000))
    else:
        for rec in recs:
            one(rec, rec["audio"])
    np.savez_compressed(d / f"chunk_{k0:05d}.lpa.npz", **lps)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(rows))
    os.replace(tmp, p)
    return name, k0, len(rows)


def load(name: str, lpa: bool = False) -> dict:
    """{utt id: row} of a finished dump (name = <set> or <set>-<lang>)."""
    d = out_dir(name)
    out = {}
    for p in sorted(d.glob("chunk_*.pkl")):
        out.update(pickle.loads(p.read_bytes()))
    if lpa:
        for p in sorted(d.glob("chunk_*.lpa.npz")):
            with np.load(p) as z:
                for k in z.files:
                    if k in out:
                        out[k]["lpa"] = z[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    from bench.data.common import free_gb

    langs = list(LANGS) if a.lang == "all" else a.lang.split(",")
    if not a.set.startswith("fleurs"):
        langs = ["en"]
    jobs = []
    for lg in langs:
        nrec = len(records(a.set, lg, a.n))
        jobs += [(a.set, lg, a.n, k0) for k0 in range(0, nrec, CHUNK)]
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor

    # one language at a time (each worker then holds one scorer), a few chunks submitted at once,
    # so a low-disk stop takes effect within a few chunks
    workers = min(a.workers, 3)
    with ProcessPoolExecutor(workers, max_tasks_per_child=40) as ex:
        for j0 in range(0, len(jobs), workers):
            if free_gb() < 8.0:
                raise SystemExit(f"free disk {free_gb():.1f} GB, under 8 GB: stopping")
            for j, (name, k0, m) in enumerate(ex.map(_job, jobs[j0:j0 + workers]), start=j0):
                if m:
                    print(f"{name} chunk {k0} ({m} clips) {j + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
