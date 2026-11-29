"""Explain a C++ / Python difference of scripts/cpp_parity.py --full on one clip.

    python scripts/cpp_flip_check.py <lang> <clip id>     (after the parity run of that language)

Does a C++ / Python difference come from the speech model's output? Score the clip in Python twice:
once as usual, once with the C++ tool's adapted posteriors put in place of Python's (everything else,
internal layers included, Python's own). If the second run gives the C++ value, the porting is exact
and the difference is the speech model's last bits flipping a tree branch."""
import hashlib, json, os, subprocess, sys
import numpy as np, soundfile as sf
from pronunciada.core import score_phones
from pronunciada.scorer import Scorer
lang, cid = sys.argv[1], sys.argv[2]
work = os.path.expanduser(f"~/.cache/pronunciada/cpp/parity/{lang}-full/{cid}")
C = os.path.expanduser("~/.cache/pronunciada/cpp")
out = work + ".cpp_lp.f32"
subprocess.run([os.environ.get("PRONUNCIADA_CPP_TOOL", C + "/build/pronunciada/csrc/pronunciada-score"), "--model", C + "/model/model.q4.scoring.onnx",
                "--bundle", C + f"/bundles/pronunciada-{lang}.bin", "--wav", work + ".wav", "--dump-posteriors", out], check=True)
wav, _ = sf.read(work + ".wav", dtype="float32")
tgt = json.load(open(work + ".target.json"))
cpp = json.load(open(work + ".e2e.json"))
sc = Scorer(lang, frontend=False)
a = score_phones(wav, 16000, tgt, lang, scorer=sc)
key = hashlib.sha1(np.clip(wav.astype(np.float32), -1, 1).tobytes()).hexdigest()
lpa, fb, emb = sc._lp_cache[key]
lp_c = np.fromfile(out, np.float32).reshape(lpa.shape)
print("posteriors: largest |C++ - Python|", float(np.abs(lp_c - lpa).max()))
sc._lp_cache[key] = (lp_c, fb, emb)
b = score_phones(wav, 16000, tgt, lang, scorer=sc)
da, db = sc.details(a), sc.details(b)
flat_c = [p for w in cpp["words"] for p in w["phones"]]
for i in range(len(flat_c)):
    for name, pa, pb, pc in (("sound score", da["phone_score"][i], db["phone_score"][i], flat_c[i].get("score")),):
        if pc is not None and abs(pa - pc) > 1e-4:
            print(f"sound {i} {flat_c[i]['ipa']}: {name} Python {pa:.6f}, Python on the C++ posteriors {pb:.6f}, C++ {pc:.6f}")
pa = [p.prob for w in a.words for p in w.phones]; pb = [p.prob for w in b.words for p in w.phones]
for i, p in enumerate(flat_c):
    if abs(pa[i] - p["prob"]) > 1e-4:
        print(f"sound {i} {p['ipa']}: probability Python {pa[i]:.6f}, Python on the C++ posteriors {pb[i]:.6f}, C++ {p['prob']:.6f}")
