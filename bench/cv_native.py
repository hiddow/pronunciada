"""Training data for a "how native does this sound" score: Common Voice speakers who declare a native
or a non-native accent, from the TRAIN split only.

    python -m bench.cv_native select --locales de,fr,en     # metadata only
    python -m bench.cv_native fetch  --locales de,fr,en     # stream the tar shards, keep the selected clips
    python -m bench.cv_native records --locales de,fr,en    # one JSONL of records for bench.learnerbench.dump_inputs

Common Voice's train, dev and test splits have no speaker in common, and the cv-real benchmark
(bench/cv_build.py) is built from dev, test and invalidated clips only, so nothing selected here shares
a speaker with it. Labels: bench.cv_build.nativeness on the self-declared accent string. Clip rules as
in cv-real (1 to 15 s, text rule). Non-native clips: at most CAP_NN[locale] per speaker; native clips:
the same number, at most CAP_NAT per speaker, drawn from the shards that are read anyway. Selection and
audio stay in $PRONUNCIADA_CACHE/data/cv-native/ and data/cv-real/audio/; nothing is committed.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from bench import cv_build as CB

CAP_NN = {"de": 40, "fr": 40, "en": 8}
CAP_NAT = 3
MAX_NN = 5000
MAX_SHARDS: dict = {}            # locale -> read only the first shards of its train split (none limited)
SEED = 20261128


def root():
    d = CB.cache_root() / "data" / "cv-native"
    d.mkdir(parents=True, exist_ok=True)
    return d


def meta(loc: str) -> None:
    import os

    import requests

    for f in ("train", "clip_durations"):
        dst = CB.meta_dir(loc) / f"{f}.tsv"
        if not dst.exists():
            r = requests.get(f"{CB.HF}/transcript/{loc}/{f}.tsv", timeout=600)
            r.raise_for_status()
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(r.content)
            os.replace(tmp, dst)


def select(loc: str) -> dict:
    meta(loc)
    durs = CB.durations(loc)
    rng = random.Random(f"{SEED}:{loc}")
    rows = CB.read_tsv(CB.meta_dir(loc) / "train.tsv")
    lim = MAX_SHARDS.get(loc, 10 ** 9) * CB.SHARD_ROWS
    pools = {"nonnative": defaultdict(list), "native": defaultdict(list)}
    c = Counter()
    for i, r in enumerate(rows[:lim]):
        k = CB.nativeness(loc, r.get("accents") or "")
        if k == "unknown":
            continue
        row = CB._row(r, loc, "train", i // CB.SHARD_ROWS, durs.get(r["path"]))  # noqa: SLF001
        why = CB.dur_rule(row["dur"]) or CB.text_rule(row["sentence"], loc)
        if why:
            c[f"{k}:{why}"] += 1
            continue
        pools[k][row["client_id"]].append(row)
    nn = []
    for spk in sorted(pools["nonnative"]):
        v = pools["nonnative"][spk]
        rng.shuffle(v)
        nn += v[: CAP_NN[loc]]
    rng.shuffle(nn)
    nn = nn[:MAX_NN]
    shards = {r["src_shard"] for r in nn}
    nat = []
    for spk in sorted(pools["native"]):
        v = [r for r in pools["native"][spk] if r["src_shard"] in shards]
        rng.shuffle(v)
        nat += v[:CAP_NAT]
    rng.shuffle(nat)
    nat = nat[: len(nn)]
    sel = {"locale": loc, "nonnative": nn, "native": nat,
           "counts": {"rows_read": min(len(rows), lim), "dropped": dict(c),
                      "nonnative": len(nn), "nonnative_speakers": len({r["client_id"] for r in nn}),
                      "native": len(nat), "native_speakers": len({r["client_id"] for r in nat}),
                      "shards": sorted(shards)}}
    (root() / f"select_{loc}.json").write_text(json.dumps(sel))
    print(loc, json.dumps(sel["counts"]), flush=True)
    return sel


def fetch(loc: str, workers: int) -> None:
    sel = json.loads((root() / f"select_{loc}.json").read_text())
    want = defaultdict(set)
    for side in ("nonnative", "native"):
        for r in sel[side]:
            want[r["src_shard"]].add(r["stem"])

    def one(shard):
        res = CB._stream_shard(loc, "train", shard, want[shard])  # noqa: SLF001
        print(f"{loc} train_{shard}: {res['fetched']} of {len(want[shard])} clips, {len(res['missing'])} missing, "
              f"{res['bytes'] / 1e9:.2f} GB", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, sorted(want)))


def records(locales) -> None:
    out = []
    for loc in locales:
        sel = json.loads((root() / f"select_{loc}.json").read_text())
        for side in ("nonnative", "native"):
            for r in sel[side]:
                p = CB.audio_path(loc, r["stem"])
                if p.exists():
                    out.append({"id": f"cvn-{loc}-{r['stem']}", "audio": str(p), "text": r["sentence"],
                                "lang": CB.SCORER_LANG[loc], "speaker": f"cvn-{loc}-{r['client_id'][:16]}",
                                "dur": r["dur"], "labels": {"corpus": f"cvn-{loc}", "native": side == "native"}})
    p = root() / "records.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(len(out), "records ->", p, dict(Counter((r["lang"], r["labels"]["native"]) for r in out)), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["select", "fetch", "records"])
    ap.add_argument("--locales", default="de,fr,en")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    locs = a.locales.split(",")
    if a.step == "records":
        return records(locs)
    for loc in locs:
        select(loc) if a.step == "select" else fetch(loc, a.workers)


if __name__ == "__main__":
    main()
