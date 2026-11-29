"""What the pitch tracker's directly summed correlation changes (pronunciada/prosody/f0.py).

    python scripts/f0_silence_check.py speed    # time per sentence, FFT against direct, 60 clips per language given
    python scripts/f0_silence_check.py parity   # the 600 C++ parity clips: what moves, and the 1e-6-louder test
    python scripts/f0_silence_check.py zeros    # runs of exact zeros in the benchmark audio (reads audio only)

The earlier computation stays behind PRONUNCIADA_F0_FFT=1 (pronunciada.prosody.f0.CORRELATION); this
script switches it per call. Raw results: ~/.cache/pronunciada/f0_silence/*.json; the write-up is
results/f0_silence_2026-11.md. "zeros" scores nothing: it only decodes each recording and measures
its longest run of samples that are exactly 0.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LANGS = ["en", "de", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh"]
OUT = Path("~/.cache/pronunciada/f0_silence").expanduser()
TOL = 1e-4
ZERO_RUN_S = 0.025


def pick_clips(lang: str, n: int = 60) -> list[dict]:
    """The 60 FLEURS train clips per language of the C++ parity check (the same selection)."""
    from bench.data import load

    recs = sorted(load("fleurs", split="train", lang=lang), key=lambda r: r["id"])
    by_id = {r["id"]: r for r in recs}
    practice = json.loads((ROOT / "bench/opt/clips.json").read_text())["practice"]["ids"][lang]
    out = [by_id[i] for i in practice if i in by_id]
    rest = [r for r in recs if r["id"] not in set(practice)]
    order = np.random.default_rng(20261129 + LANGS.index(lang)).permutation(len(rest))
    for i in order:
        if len(out) >= n:
            break
        out.append(rest[i])
    return out[:n]


def values(res, scorer) -> dict[str, float]:
    """Every compared number of a result, by path (the fields of the C++ parity check)."""
    det = scorer.details(res)
    v = {"prob": res.prob, "nativeness": res.nativeness}
    v.update({f"scores.{k}": x for k, x in res.scores.items()})
    a = 0
    for i, w in enumerate(res.words):
        for k in ("prob", "sounds_prob", "present_prob", "tone_prob", "stress_prob", "length_prob"):
            v[f"w{i}.{k}"] = getattr(w, k)
        v[f"w{i}.score"] = det["word_accuracy"][i]
        for j, s in enumerate(w.syllables):
            for k in ("tone_prob", "stress_prob", "prob"):
                v[f"w{i}.s{j}.{k}"] = getattr(s, k, None)
        for j, p in enumerate(w.phones):
            v[f"w{i}.p{j}.prob"] = p.prob
            v[f"w{i}.p{j}.p_lenient"] = p.features["p_lenient"]
            v[f"w{i}.p{j}.p_strict"] = p.features["p_strict"]
            v[f"w{i}.p{j}.length_prob"] = getattr(p, "length_prob", None)
            v[f"w{i}.p{j}.score"] = det["phone_score"][a + j]
        a += len(w.phones)
    out = {}
    for k, x in v.items():
        if x is None:
            continue
        x = float(x)
        if np.isfinite(x):
            out[k] = x
    return out


def compare(a: dict, b: dict) -> dict:
    keys = sorted(a.keys() & b.keys())
    d = np.array([abs(a[k] - b[k]) for k in keys]) if keys else np.zeros(0)
    over = sorted({k.rsplit(".", 1)[-1] for k, x in zip(keys, d) if x > TOL})
    return {"values": len(keys), "changed": int((d > 0).sum()), "over": int((d > TOL).sum()),
            "max": float(d.max()) if len(d) else 0.0, "fields_over": over}


def score_with(method: str, scorer, wav, text):
    from pronunciada.prosody import f0 as F0

    F0.CORRELATION = method
    try:
        return scorer.score(wav, text)
    finally:
        F0.CORRELATION = "direct"


def speed(a) -> None:
    from pronunciada.audio import load_audio
    from pronunciada.prosody import f0 as F0
    from pronunciada.scorer import Scorer

    rows = {}
    for lang in a.langs:
        sc = Scorer(lang)
        clips = [(load_audio(c["audio"]), c["text"]) for c in pick_clips(lang)]
        for m in ("fft", "direct"):
            score_with(m, sc, *clips[0])                       # warm-up
        t = {"fft": [], "direct": []}
        tr = {"fft": [], "direct": []}
        for k, (wav, text) in enumerate(clips):
            for m in (("fft", "direct") if k % 2 == 0 else ("direct", "fft")):
                # a fresh copy each time, so that no posteriors come from the scorer's cache
                x = (wav * np.float32(1 + 1e-7 * (2 + k + (m == "direct")))).astype(np.float32)
                s = time.perf_counter()
                score_with(m, sc, x, text)
                t[m].append(time.perf_counter() - s)
                F0.CORRELATION = m
                s = time.perf_counter()
                F0.track(wav)
                tr[m].append(time.perf_counter() - s)
                F0.CORRELATION = "direct"
        rows[lang] = {"clips": len(clips), "audio_s": sum(len(w) for w, _ in clips) / 16000,
                      "sentence_ms_median": {m: float(np.median(v) * 1e3) for m, v in t.items()},
                      "sentence_ms_mean": {m: float(np.mean(v) * 1e3) for m, v in t.items()},
                      "track_ms_median": {m: float(np.median(v) * 1e3) for m, v in tr.items()},
                      "track_ms_mean": {m: float(np.mean(v) * 1e3) for m, v in tr.items()}}
        print(lang, json.dumps(rows[lang]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "speed.json").write_text(json.dumps(rows, indent=1))


def parity(a) -> None:
    from pronunciada.audio import load_audio
    from pronunciada.scorer import Scorer

    path = OUT / "parity.json"
    rows = json.loads(path.read_text()) if path.exists() else {}
    for lang in a.langs:
        sc_f, sc_d = Scorer(lang), Scorer(lang)      # one each: their own caches of posteriors
        per = []
        for c in pick_clips(lang):
            wav = load_audio(c["audio"])
            louder = (wav * np.float32(1.000001)).astype(np.float32)
            vf = values(score_with("fft", sc_f, wav, c["text"]), sc_f)
            vd = values(score_with("direct", sc_d, wav, c["text"]), sc_d)
            vfl = values(score_with("fft", sc_f, louder, c["text"]), sc_f)
            vdl = values(score_with("direct", sc_d, louder, c["text"]), sc_d)
            per.append({"id": c["id"], "change": compare(vf, vd),
                        "louder_fft": compare(vf, vfl), "louder_direct": compare(vd, vdl)})
        rows[lang] = per
        print(lang, "clips with any change:", sum(p["change"]["changed"] > 0 for p in per),
              "over 1e-4:", sum(p["change"]["over"] > 0 for p in per),
              "| louder over 1e-4, fft:", sum(p["louder_fft"]["over"] > 0 for p in per),
              "direct:", sum(p["louder_direct"]["over"] > 0 for p in per), flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=1))


# ---------------------------------------------------------------------------------- zeros

def longest_zero_run(x: np.ndarray) -> int:
    """The longest run of samples that are exactly 0 (in every channel), in samples."""
    x = np.asarray(x)
    zero = (x == 0).all(axis=1) if x.ndim > 1 else (x == 0)
    d = np.flatnonzero(np.diff(np.concatenate([[0], zero.astype(np.int8), [0]])))
    return int((d[1::2] - d[::2]).max()) if len(d) else 0


def benchmark_sets() -> dict[str, list[str]]:
    """Audio paths per data set, as the learner benchmark and the scoreboard's steps list them."""
    os.environ.setdefault("LEARNERBENCH_SKIP", "l3hk")
    from bench.data import load

    sets: dict[str, list[str]] = {}
    import bench.learnerbench as LB

    for r in LB.items():
        sets.setdefault("learner benchmark: " + r["labels"]["corpus"], []).append(r["audio"])
    for name, args in [("speechocean762 test", ("speechocean762", "test")), ("L2-ARCTIC test", ("l2arctic", "test")),
                       ("EpaDB test", ("epadb", "test")), ("OMPAL test", ("ompal", "test")),
                       ("OMPAL dev", ("ompal", "dev"))]:
        sets["scoreboard: " + name] = [r["audio"] for r in load(args[0], split=args[1])]
    for lang in LANGS:
        sets[f"scoreboard: FLEURS test {lang}"] = [r["audio"] for r in load("fleurs", split="test", lang=lang)]
    sets["scoreboard: FLEURS swap sets (distinct files)"] = sorted({r["audio"] for r in load("fleurs-swap", split="test")})
    from bench import cv_build as CB

    sets["scoreboard: cv-real test"] = sorted({r["audio"] for r in CB.load_manifest(CB.LOCALES, half="test")})
    return sets


def zeros(a) -> None:
    import soundfile as sf

    rows = {}
    for name, paths in benchmark_sets().items():
        n = hits = missing = 0
        longest = 0.0
        for p in paths:
            try:
                x, sr = sf.read(p, dtype="int32", always_2d=False)
            except Exception:  # noqa: BLE001
                missing += 1
                continue
            n += 1
            run = longest_zero_run(x) / sr
            longest = max(longest, run)
            hits += run >= ZERO_RUN_S
        rows[name] = {"recordings": len(paths), "read": n, "unreadable": missing, "with_zero_run": hits,
                      "longest_zero_run_s": round(longest, 3)}
        print(name, rows[name], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "zeros.json").write_text(json.dumps(rows, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["speed", "parity", "zeros"])
    ap.add_argument("--langs", type=lambda s: s.split(","), default=LANGS)
    a = ap.parse_args()
    {"speed": speed, "parity": parity, "zeros": zeros}[a.what](a)


if __name__ == "__main__":
    main()
