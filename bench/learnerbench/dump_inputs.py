"""Inputs of the sentence models for benchmark items, to fit a sentence head on a fitting part
(results/prereg_2026-11-28.md, amendment 4: the fitting third of L3HK).

    LEARNERBENCH_ONLY=l3hk-de python -m bench.learnerbench.dump_inputs [--workers 6] [--limit N]
    python -m bench.learnerbench.dump_inputs --jsonl FILE --name NAME      # any list of records

Every item goes through the public scorer (pronunciada.Scorer(lang, delivery=True)) with every encoder
stack exposed (PRONUNCIADA_ALL_LAYERS=1). Nothing is fitted or compared with a label here. Kept per
item under outputs/pronunciada-inputs/: the sentence table S, the delivery features and F0 summary, the
current sentence scores, word scores, and the utterance-pooled activations (mean ++ std over speech
frames) of every stack.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench.learnerbench import items, out_dir, save

NAME = "pronunciada-inputs"
_SC = None


def _init(lang: str) -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    os.environ.setdefault("PRONUNCIADA_ALL_LAYERS", "1")
    global _SC
    import pronunciada

    _SC = pronunciada.Scorer(lang, threads=1, delivery=True)


def _one(rec: dict):
    from pronunciada import delivery as D

    try:
        res = _SC.score(rec["audio"], rec["text"])
    except ValueError as e:
        return rec["id"], {"status": "error", "error": str(e)[:200]}
    c = res._pronunciada  # noqa: SLF001
    S = c["S"]
    trk = c.get("f0")
    f0 = {}
    if trk is not None and len(trk.f0):
        v = trk.f0[trk.voiced & (trk.f0 > 0)]
        if len(v):
            f0 = {"f0_med_hz": float(np.median(v)), "f0_p10_hz": float(np.percentile(v, 10)),
                  "f0_p90_hz": float(np.percentile(v, 90))}
    emb = c.get("emb")
    pooled = D.pool_embeddings(emb, c["ev"]) if emb else {}
    return rec["id"], {
        "status": "Success", "lang": rec["lang"], "speaker": rec["speaker"], "dur": float(c["dur"]),
        "prob": float(res.prob), "n_words": len(res.words),
        "S": {k: float(np.asarray(v).reshape(-1)[0]) for k, v in S.items()
              if isinstance(v, np.ndarray) and v.size == 1 and v.dtype.kind in "fib"},
        "sent": {k: float(c["sent"][f"reg_{k}"][0]) for k in ("accuracy", "fluency", "prosodic", "total")},
        "sent_z": (float(c["sent_zl"]), float(c["sent_zs"])),
        "delivery": {k: float(v) for k, v in (c.get("delivery") or {}).items()},
        "f0": f0,
        "word_prob": np.array([w.prob for w in res.words], np.float32),
        "w_reg": np.asarray(c["w_reg"], np.float32),
        "utt_layers": {k: np.asarray(v).astype(np.float16) for k, v in pooled.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--jsonl", default=None, help="records to read instead of the benchmark items")
    ap.add_argument("--name", default=NAME, help="output folder under outputs/")
    a = ap.parse_args()
    name = a.name
    os.environ.setdefault("PRONUNCIADA_ALL_LAYERS", "1")
    import pronunciada

    d = out_dir(name)
    todo = defaultdict(list)
    if a.jsonl:
        import json

        recs = [json.loads(ln) for ln in open(a.jsonl, encoding="utf-8") if ln.strip()]
    else:
        recs = items()
    for r in recs:
        if not (d / f"{r['id']}.pkl").exists():
            todo[r["lang"]].append(r)
    if a.limit:
        todo = {k: v[: a.limit] for k, v in todo.items()}
    t0 = time.time()
    for lang, rs in sorted(todo.items()):
        rs.sort(key=lambda r: -r["dur"])
        pronunciada.Scorer(lang, threads=1, delivery=True)          # one download before the pool starts
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(lang,)) as ex:
            for k, (rid, o) in enumerate(ex.map(_one, rs, chunksize=2)):
                save(name, rid, o)
        print(f"  {lang}: {len(rs)} done ({time.time() - t0:.0f} s)", flush=True)
    print("DUMP_DONE", flush=True)


if __name__ == "__main__":
    main()
