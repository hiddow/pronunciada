"""Real-learner benchmark of complete pronunciation-assessment systems (results/learner_benchmark.md).

Scope: packaged systems that take a recording and the text that was read and return sound, word and
sentence scores. Items: the four-language learner suite (bench/learners, suite4_test.jsonl: speechocean762
test, Speech Accent Archive, OMPAL test half, Heroico / USMA, LeaP German and English) plus the L2-ARCTIC
and EpaDB test splits (bench/data). Nothing is fitted, tuned or selected on any of it.

    python -m bench.heavy --lane cpu --need 25 --floor 12 -- python -m bench.learnerbench.run_pronunciada --variant fp32
    python -m bench.learnerbench.run_pronunciada --variant int8
    python -m bench.learnerbench.run_openpronounce --mode default        # in OpenPronounce's own venv (driver here)
    python -m bench.learnerbench.report                                  # tables from cached outputs only

Per-item outputs (never committed): $PRONUNCIADA_CACHE/learnerbench/outputs/<system>/<id>.pkl
"""
from __future__ import annotations

import pickle
from pathlib import Path

from bench.data.common import cache_root


def work() -> Path:
    return cache_root() / "learnerbench"


def out_dir(system: str) -> Path:
    d = work() / "outputs" / system
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(system: str, rid: str, obj) -> None:
    import os

    d = out_dir(system)
    tmp = d / f"{rid}.pkl.tmp"
    tmp.write_bytes(pickle.dumps(obj))
    os.replace(tmp, d / f"{rid}.pkl")


def load_outputs(system: str, ids=None) -> dict:
    d = work() / "outputs" / system
    out = {}
    if not d.exists():
        return out
    if ids is None:
        for p in d.glob("*.pkl"):
            out[p.stem] = pickle.loads(p.read_bytes())
    else:
        for i in ids:
            p = d / f"{i}.pkl"
            if p.exists():
                out[i] = pickle.loads(p.read_bytes())
    return out


def items() -> list[dict]:
    """Every benchmark record: suite4 (with labels.corpus) + L2-ARCTIC and EpaDB test splits + the
    LeaP later readings (labels.corpus leap-<lang>-prepost)."""
    import os

    only = tuple(x for x in os.environ.get("LEARNERBENCH_ONLY", "").split(",") if x)
    if only:        # a machine that holds only some corpora (the L3HK cloud runs): those records and nothing else
        recs = [r for r in splloc_records() + l3hk_records() + l2foc_records() if r["labels"]["corpus"].startswith(only)]
        assert recs, f"LEARNERBENCH_ONLY={only}: no records found"
        return recs
    from bench.data import load
    from bench.learners import read_jsonl, root

    recs = list(read_jsonl(root() / "suite4_test.jsonl"))
    for ds in ("l2arctic", "epadb"):
        for r in load(ds, split="test"):
            recs.append({**r, "labels": {**r["labels"], "corpus": ds, "native": False}})
    for c in ("leap-de", "leap-en"):          # later readings of LeaP speakers (pre-declared secondary only)
        p = root(c) / "prepost.jsonl"
        if p.exists():
            recs += [{**r, "labels": {**r["labels"], "corpus": f"{c}-prepost"}} for r in read_jsonl(p)]
    recs += splloc_records()
    recs += l3hk_records()
    recs += l2foc_records()
    skip = tuple(x for x in os.environ.get("LEARNERBENCH_SKIP", "").split(",") if x)
    if skip:        # a machine without some corpora's audio (the laptop has no L3HK audio): leave those out
        recs = [r for r in recs if not r["labels"]["corpus"].startswith(skip)]
    ids = [r["id"] for r in recs]
    assert len(ids) == len(set(ids))
    return recs


def splloc_records() -> list[dict]:
    """SPLLOC2 picture stories (bench/learners/splloc.py; TalkBank, evaluation only, open systems only):
    corpus "splloc2" = the primary items (learner audio through the natives' MP3 encoding), and
    "splloc2-uneq" = the same learner items cut from the unequalised audio (secondary analysis)."""
    import json

    p = cache_root() / "data" / "learners-splloc" / "test.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out.append(r)
        u = r["labels"].get("audio_unequalised")
        if u and not r["labels"]["native"]:
            out.append({**r, "id": r["id"] + "-uneq", "audio": u, "labels": {**r["labels"], "corpus": "splloc2-uneq"}})
    return out


def l2foc_records() -> list[dict]:
    """L2FOC read-aloud, natives and learners reading the same dialogue (bench/learners/l2foc.py;
    CC BY-SA): corpora "l2foc-fr" and "l2foc-it" (one test file per language, present after its build)."""
    import json

    out = []
    for lang in ("fr", "it"):
        p = cache_root() / "data" / "learners-l2foc" / f"test_{lang}.jsonl"
        if p.exists():
            out += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out


def l3hk_records() -> list[dict]:
    """L3HK learner narratives with nativeness ratings (bench/learners/l3hk.py; CC BY 4.0): corpora
    "l3hk-fr", "l3hk-de", "l3hk-es" (one test file per language, present after its build)."""
    import json

    out = []
    for lang in ("fr", "de", "es"):
        p = cache_root() / "data" / "learners-l3hk" / f"test_{lang}.jsonl"
        if p.exists():
            out += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out
