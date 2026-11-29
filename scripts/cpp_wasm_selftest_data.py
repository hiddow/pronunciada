"""Test files for the WebAssembly check of the C++ core (cpp/wasm/selftest.js).

    python scripts/cpp_wasm_selftest_data.py --dest cpp/build-wasm-simd/install/bin/wasm [--clips 20]

Copies, per language, the first --clips recordings of the parity runs (scripts/cpp_parity.py must have
been run: English without --tone, Mandarin with --tone) with their targets and with the result of the
native C++ tool on the same file, and writes tests/manifest.json. The check then scores the same
files in the browser or under Node and compares every number with the native result.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

WORK = Path("~/.cache/pronunciada/cpp/parity").expanduser()
SOURCES = {"en": "en", "zh": "zh-tone"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--clips", type=int, default=20)
    a = ap.parse_args()
    out = {}
    for lang, folder in SOURCES.items():
        src = WORK / folder
        rows = [ln.split("\t") for ln in (src / "list_e2e.tsv").read_text(encoding="utf-8").splitlines() if ln]
        d = a.dest / "tests" / lang
        d.mkdir(parents=True, exist_ok=True)
        out[lang] = []
        for wav, target, expected in (r[:3] for r in rows[:a.clips]):
            cid = Path(wav).stem
            for f in (wav, target, expected):
                shutil.copy(f, d / Path(f).name)
            out[lang].append({"id": cid, "wav": f"tests/{lang}/{Path(wav).name}",
                              "target": f"tests/{lang}/{Path(target).name}",
                              "expected": f"tests/{lang}/{Path(expected).name}"})
    (a.dest / "tests" / "manifest.json").write_text(json.dumps({"clips": out}, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in out.items()}, "->", a.dest / "tests")


if __name__ == "__main__":
    main()
