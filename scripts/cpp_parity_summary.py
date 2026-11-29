"""One table for the ten languages from the parity runs of scripts/cpp_parity.py --full.

    python scripts/cpp_parity_summary.py [--out results/cpp_parity_summary.md]

Reads results/tables/cpp_parity_<lang>.json (and the short-clip and number runs when present).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGS = ["en", "de", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh"]
NAMES = {"en": "English", "de": "German", "es": "Spanish", "fr": "French", "it": "Italian", "ja": "Japanese",
         "ko": "Korean", "pt": "Portuguese", "ru": "Russian", "zh": "Mandarin"}
EXTRA = {"fr_short": "French, short clips (carrier recordings)", "es_numbers": "Spanish, prompts with numbers"}


def row(name: str, d: dict) -> str:
    s = d["summary"]
    direct = s.get("direct", s["e2e"])
    n = len(d["clips"])
    values = sum(r["values"] for r in direct["rows"].values())
    over = [(k, r["over_tol"], r["max"]) for k, r in direct["rows"].items() if r["over_tol"]]
    within = n - s["e2e"].get("clips_over_tol", 0)
    unstable = s["e2e"].get("python_self_unstable_clips", 0)
    worst = ", ".join(f"{k}: {c} value{'s' if c > 1 else ''} at {m:.1e}" for k, c, m in over) or "none"
    return (f"| {name} | {n} | {values:,} | {direct['max']:.1e} | {worst} | {within} of {n} | {unstable} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "cpp_parity_summary.md")
    a = ap.parse_args()
    T = ROOT / "results" / "tables"
    L = ["# C++ core against the Python package: ten languages", "",
         "Every language against the default product (`Scorer(lang, frontend=False)`, nothing switched off), "
         "60 FLEURS train clips each, from the WAV file (the C++ tool's own features, speech model and adapter). "
         "Compared: the sentence probability, the four sentence scores and nativeness; per word the probability, "
         "its parts (sounds, was it said, tone, stress, length) and the 0-10 score; per syllable the tone, stress "
         "and character scores; per sound the probability, its lenient and strict forms, the 0-2 score and the "
         "length probability; every timestamp and \"heard instead\". Tolerance 1e-4.", "",
         "The reference is Python with one change made inside `scripts/cpp_parity.py` only: the pitch tracker's "
         "correlation summed directly instead of through NumPy's single-precision FFT, whose rounding noise "
         "decides the pitch in digital silence (see `results/cpp_parity_zh.md`). The column \"against the "
         "unchanged package\" is the comparison without that change; \"Python unstable\" counts the clips on "
         "which the unchanged package itself moves by more than 1e-4 when the recording is one part in a "
         "million louder.", "",
         "| language | clips | values compared | largest difference | values over 1e-4 | clips within 1e-4 of the unchanged package | Python unstable |",
         "|---|---|---|---|---|---|---|"]
    for lang in LANGS:
        f = T / f"cpp_parity_{lang}.json"
        if f.exists():
            L.append(row(NAMES[lang], json.loads(f.read_text())))
    for key, name in EXTRA.items():
        f = T / f"cpp_parity_{key}.json"
        if f.exists():
            L.append(row(name, json.loads(f.read_text())))
    L += ["", "## The five values that were over 1e-4 before 29 November, evening", "",
          "The first full run had one value over the tolerance in five places (table below). The C++ posteriors put "
          "into Python gave the C++ numbers on every one (`scripts/cpp_flip_check.py`), so the difference was in "
          "the frame posteriors. Comparing each stage on these clips found where: the features and the speech "
          "model's output are bit-identical between the C++ tool (ONNX Runtime 1.28.2) and the Python package "
          "(ONNX Runtime 1.32.0); the whole difference came from the adapter's matrix product, which NumPy hands "
          "to Apple's Accelerate library and the C++ adapter summed in another order. An earlier version of this "
          "page blamed the ONNX Runtime versions; that was wrong.", "",
          "On Apple systems the C++ adapter now calls the same Accelerate routine (`cblas_sgemm`, build option "
          "`PRONUNCIADA_USE_ACCELERATE`, on by default), its posteriors are bit-identical to Python's, and the "
          "table above has no value over the tolerance. Builds for other systems (WebAssembly, Android, Linux) "
          "keep the portable product and can differ from Python in the last bits of a posterior, as these five "
          "values did.", "",
          "| clip | value | before the fix | after |", "|---|---|---|---|",
          "| `fleurs-de-train-13993343083184598341` | a sound's 0-2 score | 5.4e-4 | within 1e-4 |",
          "| `fleurs-fr-train-1221853642798676695` | a sound's 0-2 score | 1.1e-3 | within 1e-4 |",
          "| `fleurs-ru-train-11537573224966048001` | a vowel's probability | 2.1e-4 | within 1e-4 |",
          "| `fleurs-ja-train-16839407793754876766` | a sound's length probability | 6.3e-3 | within 1e-4 |",
          "| `fleurs-es-train-10063558363705353521` (numbers) | a sound's probability | 1.4e-4 | within 1e-4 |",
          "", "Per-language reports: `results/cpp_parity_<lang>.md`."]
    a.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-16:]))


if __name__ == "__main__":
    main()
