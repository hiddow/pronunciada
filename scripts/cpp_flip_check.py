"""Explain a C++ / Python difference of scripts/cpp_parity.py --full on one clip.

    python scripts/cpp_flip_check.py <lang> <clip id> [<work folder>]   (after the parity run of that language)

The clip is scored by Python twice, both times with the pitch tracker's correlation summed directly (the
parity reference): once as usual, once with the C++ tool's adapted frame posteriors put in place of
Python's (everything else, the internal layers included, Python's own). Both are compared with the C++
result, every output. When the second comparison is clean, the porting is exact on this clip and the
difference comes from the last bits of the speech model's output (ONNX Runtime 1.28.2 in C++ against the
Python package's, fbank, adapter order) moving a tree branch or a threshold.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> None:
    import soundfile as sf

    import cpp_parity as CP
    from pronunciada.core import score_phones
    from pronunciada.prosody import f0 as F0
    from pronunciada.scorer import Scorer

    lang, cid = sys.argv[1], sys.argv[2]
    folder = sys.argv[3] if len(sys.argv) > 3 else f"{lang}-full"
    C = Path("~/.cache/pronunciada/cpp").expanduser()
    work = C / "parity" / folder / cid
    out = f"{work}.cpp_lp.f32"
    tool = os.environ.get("PRONUNCIADA_CPP_TOOL", str(C / "build/pronunciada/csrc/pronunciada-score"))
    subprocess.run([tool, "--model", str(C / "model/model.q4.scoring.onnx"), "--bundle",
                    str(C / f"bundles/pronunciada-{lang}.bin"), "--wav", f"{work}.wav", "--dump-posteriors", out],
                   check=True)
    wav, _ = sf.read(f"{work}.wav", dtype="float32")
    tgt = json.loads(Path(f"{work}.target.json").read_text(encoding="utf-8"))
    cpp = CP.normalise(json.loads(Path(f"{work}.e2e.json").read_text(encoding="utf-8")))
    sc = Scorer(lang, frontend=False)
    F0.np = CP.DirectCorrelation()
    try:
        a = score_phones(wav, 16000, tgt, lang, scorer=sc)
        da = CP.as_dict(a, sc)
        key = hashlib.sha1(np.clip(wav.astype(np.float32), -1, 1).tobytes()).hexdigest()
        lpa, fb, emb = sc._lp_cache[key]  # noqa: SLF001
        lp_c = np.fromfile(out, np.float32).reshape(lpa.shape)
        sc._lp_cache[key] = (lp_c, fb, emb)  # noqa: SLF001
        db = CP.as_dict(score_phones(wav, 16000, tgt, lang, scorer=sc), sc)
    finally:
        F0.np = np
    print(f"posteriors: largest |C++ - Python| {float(np.abs(lp_c - lpa).max()):.2e}")
    for name, d in (("Python", da), ("Python on the C++ posteriors", db)):
        dd = CP.diff(d, cpp)
        worst = sorted(((max(v), k) for k, v in dd["fields"].items() if v), reverse=True)[:3]
        print(f"{name} against C++: " + ", ".join(f"{k} {v:.2e}" for v, k in worst))


if __name__ == "__main__":
    main()
