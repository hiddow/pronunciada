"""Assemble the local browser page of the C++ core (cpp/wasm) with everything it reads.

    python scripts/make_cpp_demo.py [--dest cpp/build-wasm-simd/install/bin/wasm] [--tests 10]

Run after `cpp/build-wasm-simd.sh` (the module and the page) and after `scripts/cpp_parity.py --full`
for the ten languages (their recordings, targets and native C++ results are reused). Writes, next to
the page:
    models/model.onnx               the speech model with the layers the scorer reads (model.q4.scoring.onnx)
    models/pronunciada-<lang>.bin   the ten language files (scripts/export_cpp_bundle.py)
    samples/<lang>.wav, .target.json  one recording per language (FLEURS train, CC BY 4.0) for
                                    "measure this device"
    sentences.json                  the sentences shown on the page with their expected sounds
                                    (pronunciada.core.phones_for, computed here, never in the browser)
    tests/manifest.json, tests/<lang>/  the WebAssembly check (selftest.html, selftest.js): recordings,
                                    targets and the native tool's results for the same files
    ort/                            onnxruntime-web's threaded runtime (npm package onnxruntime-web,
                                    MIT), used only when the page is cross-origin isolated
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = Path("~/.cache/pronunciada/cpp").expanduser()
LANGS = ["en", "de", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh"]
NAMES = {"en": "English", "de": "Deutsch", "es": "Español", "fr": "Français", "it": "Italiano",
         "ja": "日本語", "ko": "한국어", "pt": "Português", "ru": "Русский", "zh": "中文"}
# short everyday sentences, written for this page
SENTENCES = {
    "en": ["Good morning, how are you today?", "The weather is lovely this afternoon.",
           "I would like a cup of coffee, please."],
    "de": ["Guten Morgen, wie geht es dir?", "Das Wetter ist heute sehr schön.",
           "Ich hätte gern eine Tasse Kaffee."],
    "es": ["Buenos días, ¿cómo estás?", "Hoy hace muy buen tiempo.", "Quisiera una taza de café, por favor."],
    "fr": ["Bonjour, comment allez-vous ?", "Il fait très beau aujourd'hui.",
           "Je voudrais une tasse de café, s'il vous plaît."],
    "it": ["Buongiorno, come stai?", "Oggi il tempo è molto bello.", "Vorrei una tazza di caffè, per favore."],
    "ja": ["おはようございます。", "今日はとても良い天気です。", "コーヒーを一杯ください。"],
    "ko": ["안녕하세요, 잘 지내세요?", "오늘은 날씨가 아주 좋아요.", "커피 한 잔 주세요."],
    "pt": ["Bom dia, como você está?", "Hoje o tempo está muito bonito.", "Eu queria um café, por favor."],
    "ru": ["Доброе утро, как дела?", "Сегодня очень хорошая погода.", "Я бы хотел чашку кофе, пожалуйста."],
    "zh": ["早上好，你好吗？", "今天天气很好。", "请给我一杯咖啡。"],
}


def target_for(text: str, lang: str) -> dict:
    """The expected sounds, with the two word marks the C++ core reads from the target (uncertain, oov)."""
    from pronunciada import uncertain_word as UW
    from pronunciada import word_lang as WL
    from pronunciada.core import phones_for, reference_from_target

    t = phones_for(text, lang)
    ref = reference_from_target(t, lang)
    for w, u, o in zip(t["words"], UW.flags(ref), WL.oov_words(ref)):
        w["uncertain"] = bool(u)
        w["oov"] = bool(o)
    return t


def write_pcm16(src: Path, dest: Path) -> None:
    import soundfile as sf

    wav, sr = sf.read(src, dtype="float32")
    sf.write(dest, np.clip(wav, -1, 1), sr, subtype="PCM_16")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, default=ROOT / "cpp/build-wasm-simd/install/bin/wasm")
    ap.add_argument("--tests", type=int, default=10, help="recordings per language in the WebAssembly check")
    ap.add_argument("--ort-web", type=Path,
                    default=Path("~/.cache/pronunciada/cpp-tools/ort-web/dl/package").expanduser(),
                    help="the unpacked npm package onnxruntime-web (1.31.1)")
    a = ap.parse_args()
    d = a.dest
    (d / "models").mkdir(parents=True, exist_ok=True)
    (d / "samples").mkdir(exist_ok=True)
    shutil.copy(CACHE / "model" / "model.q4.scoring.onnx", d / "models" / "model.onnx")
    (d / "ort").mkdir(exist_ok=True)
    for f in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        shutil.copy(a.ort_web / "dist" / f, d / "ort" / f)
    ver = json.loads((a.ort_web / "package.json").read_text(encoding="utf-8"))["version"]
    (d / "ort" / "README.txt").write_text(
        f"onnxruntime-web {ver} (npm), MIT License, Copyright (c) Microsoft Corporation.\n"
        "Only the threaded WebAssembly runtime is copied here.\n", encoding="utf-8")
    sizes = {"model": (d / "models" / "model.onnx").stat().st_size}
    manifest = {"model": "models/model.onnx", "clips": {}}
    sent = {"languages": []}
    for lang in LANGS:
        shutil.copy(CACHE / "bundles" / f"pronunciada-{lang}.bin", d / "models" / f"pronunciada-{lang}.bin")
        sizes[lang] = (d / "models" / f"pronunciada-{lang}.bin").stat().st_size
        work = CACHE / "parity" / f"{lang}-full"
        rows = [ln.split("\t") for ln in (work / "list_e2e.tsv").read_text(encoding="utf-8").splitlines() if ln]
        wav0, tgt0 = rows[0][0], rows[0][1]
        write_pcm16(Path(wav0), d / "samples" / f"{lang}.wav")
        shutil.copy(tgt0, d / "samples" / f"{lang}.target.json")
        t = d / "tests" / lang
        t.mkdir(parents=True, exist_ok=True)
        manifest["clips"][lang] = []
        for wav, target, expected in (r[:3] for r in rows[:a.tests]):
            for f in (wav, target, expected):
                shutil.copy(f, t / Path(f).name)
            manifest["clips"][lang].append({"id": Path(wav).stem, "wav": f"tests/{lang}/{Path(wav).name}",
                                            "target": f"tests/{lang}/{Path(target).name}",
                                            "expected": f"tests/{lang}/{Path(expected).name}"})
        sent["languages"].append({"lang": lang, "name": NAMES[lang], "bundle_bytes": sizes[lang],
                                  "sentences": [{"text": s, "target": target_for(s, lang)} for s in SENTENCES[lang]]})
    sent["model_bytes"] = sizes["model"]
    (d / "tests" / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (d / "sentences.json").write_text(json.dumps(sent, ensure_ascii=False), encoding="utf-8")
    print({k: round(v / 1e6, 2) for k, v in sizes.items()}, "MB ->", d)


if __name__ == "__main__":
    main()
