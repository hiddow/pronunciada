"""Typed sentences on the browser page against the Python package, per language.

    python scripts/cpp_typed_check.py prepare [--per-lang 5]
    (serve the page with scripts/serve_cpp_demo.py --results ..., start scripts/text_targets_server.py,
     open selftest.html?manifest=tests/typed.json&targets=<server>/v1/targets[&threads=N])
    python scripts/cpp_typed_check.py report [--log ~/.cache/pronunciada/cpp/wasm-measure/typed-threads-0-...log]

prepare: picks recordings (FLEURS train, not among the 60 parity clips, prompt at most 200 characters;
per language one prompt with a digit, and for Japanese and Mandarin prompts with kanji / Chinese
characters), writes them and tests/typed.json (text only, no target) next to the page, and scores each
with the package as a visitor's sentence would be: Scorer(lang).score(audio, text), the default product.
report: the page got each target from the text server and scored the recording on the device; every
output is compared with Python (tolerance 1e-4), and the served target with phones_for.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cpp_parity as P  # noqa: E402

LANGS = P.LANGS
CACHE = P.CACHE
PAGE = ROOT / "cpp/build-wasm-simd/install/bin/wasm"
WORK = CACHE / "typed"
TOL = 1e-4
CJK = re.compile(r"[一-鿿]")


def pick(lang: str, n: int) -> list[dict]:
    from bench.data import load

    used = set()
    for row in (CACHE / "parity" / f"{lang}-full" / "list_e2e.tsv").read_text(encoding="utf-8").splitlines():
        if row:
            used.add(Path(row.split("\t")[0]).stem)
    recs = sorted((r for r in load("fleurs", split="train", lang=lang)
                   if r["id"] not in used and len(r["text"]) <= 200), key=lambda r: r["id"])
    rng = np.random.default_rng(20261130 + LANGS.index(lang))
    order = [recs[i] for i in rng.permutation(len(recs))]
    out = [next(r for r in order if re.search(r"\d", r["text"]))]
    for r in order:
        if len(out) >= n:
            break
        if r in out or (lang in ("ja", "zh") and not CJK.search(r["text"])):
            continue
        out.append(r)
    return out


def scorers(lang: str):
    from pronunciada.scorer import Scorer

    return Scorer(lang), Scorer(lang)  # the second for the direct-correlation reference (own cache)


def prepare(a) -> None:
    import soundfile as sf

    from pronunciada.audio import load_audio
    from pronunciada.prosody import f0 as F0

    manifest = {"model": "models/model.onnx", "clips": {}}
    ref = {}
    for lang in LANGS:
        sc, sc_direct = scorers(lang)
        d = PAGE / "tests" / "typed" / lang
        d.mkdir(parents=True, exist_ok=True)
        manifest["clips"][lang] = []
        for c in pick(lang, a.per_lang):
            wav = load_audio(c["audio"])
            sf.write(d / f"{c['id']}.wav", wav, 16000, subtype="FLOAT")
            manifest["clips"][lang].append({"id": c["id"], "wav": f"tests/typed/{lang}/{c['id']}.wav", "text": c["text"]})
            res = sc.score(wav, c["text"])
            F0.np = P.DirectCorrelation()
            try:
                res_d = sc_direct.score(wav.copy(), c["text"])
            finally:
                F0.np = np
            ref[c["id"]] = {"lang": lang, "text": c["text"], "python": P.as_dict(res, sc),
                            "python_direct": P.as_dict(res_d, sc_direct)}
        print(lang, [c["text"][:40] for c in manifest["clips"][lang]], flush=True)
    (PAGE / "tests" / "typed.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "reference.json").write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")


def report(a) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from text_targets_server import device_target

    ref = json.loads((WORK / "reference.json").read_text(encoding="utf-8"))
    runs = []
    for log in a.log:
        d = json.loads(Path(log).expanduser().read_text(encoding="utf-8"))
        threads = d["summary"][0]["threads"] if d["summary"] else "?"
        runs.append((threads, d["clips"]))
    L = ["# Typed sentences: the browser page against the Python package", "",
         "Written by `scripts/cpp_typed_check.py`. For each language, recordings whose prompt the page treats as a "
         "visitor's typed sentence: the page sends only the text to `scripts/text_targets_server.py`, gets the "
         "target back and scores the recording on the device (WebAssembly). Python: "
         "`Scorer(lang).score(audio, text)`, the default product with its own text front-end. Tolerance 1e-4 on "
         "every probability and score; timestamps and \"heard instead\" must match.", "",
         "Recordings: FLEURS train (CC BY 4.0), none of them among the 60 parity clips, prompts of at most 200 "
         "characters; per language one prompt with a digit; Japanese and Mandarin prompts all contain kanji / "
         "Chinese characters. \"Direct correlation\" is the parity reference of `scripts/cpp_parity.py` (the pitch "
         "tracker's correlation summed directly); \"unchanged\" is the package as it is.", ""]
    for threads, clips in runs:
        by_lang: dict[str, list] = {}
        for c in clips:
            by_lang.setdefault(c["lang"], []).append(c)
        L += [f"## Speech model: {'the single-thread build' if threads == 'single-thread build' else f'{threads} threads'}",
              "", "| language | clips | target = phones_for | values compared | largest difference, direct correlation "
              "| over 1e-4 | largest difference, unchanged | clips within 1e-4, unchanged |", "|---|---|---|---|---|---|---|---|"]
        worst = []
        for lang in LANGS:
            cs = by_lang.get(lang, [])
            # compared as values: the page's JSON writes 1.0 as 1
            same_target = sum(c["target"] == device_target(ref[c["id"]]["text"], lang) for c in cs)
            dd, du, within = [], [], 0
            for c in cs:
                r = P.normalise(c["result"])
                x = P.diff(ref[c["id"]]["python_direct"], r)
                y = P.diff(ref[c["id"]]["python"], r)
                dd.append(x)
                du.append(y)
                sy = P.summarise([y], TOL)
                within += sy["pass"]
                sx = P.summarise([x], TOL)
                if not sx["pass"]:
                    lab = max(sx["rows"], key=lambda k: sx["rows"][k]["max"])
                    worst.append(f"`{c['id']}` ({lang}): {lab}, {sx['rows'][lab]['max']:.2e}; other: "
                                 + ", ".join(f"{k} {v}" for k, v in sx["other"].items() if v and k.endswith("mismatch")
                                             or (k == "missing" and v)))
            sd, su = P.summarise(dd, TOL), P.summarise(du, TOL)
            over = sum(r["over_tol"] for r in sd["rows"].values()) + sum(
                v for k, v in sd["other"].items() if k.endswith("mismatch") or k == "missing")
            L.append(f"| {lang} | {len(cs)} | {same_target} of {len(cs)} | {sum(r['values'] for r in sd['rows'].values()):,} "
                     f"| {sd['max']:.1e} | {over} | {su['max']:.1e} | {within} of {len(cs)} |")
        L += [""]
        if worst:
            L += ["Clips over the tolerance against the direct-correlation reference:", ""] + [f"- {w}" for w in worst] + [""]
    L += ["Prompts:", ""]
    for cid, r in ref.items():
        L.append(f"- {r['lang']} `{cid}`: {r['text']}")
    out = ROOT / "results" / "cpp_typed_check.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--per-lang", type=int, default=5)
    r = sub.add_parser("report")
    r.add_argument("--log", nargs="+", required=True)
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else report(a)


if __name__ == "__main__":
    main()
