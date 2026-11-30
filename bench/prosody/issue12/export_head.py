"""Write the trained head (cap/head_gb.pkl from head.py test mode) to
pronunciada/data/prosody/tone_zh_isolated.{npz,json} for pronunciada.prosody.isolated (numpy only).
usage: python -I export_head.py REPO   (run from ~/.cache/pronunciada/issue12)"""
import json
import pickle
import sys

import numpy as np

W = sys.argv[1]
m = pickle.load(open("cap/head_gb.pkl", "rb"))
feat, thr, left, right, leaf, val, roots, cls = [], [], [], [], [], [], [], []
off = 0
for it in m._predictors:
    for k, t in enumerate(it):
        nd = t.nodes
        roots.append(off); cls.append(k)
        feat.append(nd["feature_idx"].astype(np.int16)); thr.append(nd["num_threshold"].astype(np.float64))
        left.append((nd["left"] + off).astype(np.int32)); right.append((nd["right"] + off).astype(np.int32))
        leaf.append(nd["is_leaf"].astype(bool)); val.append(nd["value"].astype(np.float64))
        off += len(nd)
np.savez_compressed(f"{W}/pronunciada/data/prosody/tone_zh_isolated.npz", feature=np.concatenate(feat),
                    threshold=np.concatenate(thr), left=np.concatenate(left), right=np.concatenate(right),
                    leaf=np.concatenate(leaf), value=np.concatenate(val).astype(np.float32),
                    roots=np.array(roots, np.int32), cls=np.array(cls, np.int8),
                    baseline=m._baseline_prediction.reshape(-1).astype(np.float64))
meta = {"kind": "isolated-syllable tone head (issue 12)", "tones": [1, 2, 3, 4], "logit_shift": 0.659,
        "n_features": int(m.n_features_in_),
        "trained_on": "AISHELL-3 train speakers, last syllable cut out (Apache-2.0); Common Voice 22.0 zh-CN "
                      "one-character clips, dev-half speakers (CC0)",
        "model": "sklearn HistGradientBoostingClassifier, 400 iterations, 31 leaves, learning rate 0.05, l2 1.0, tones balanced",
        "notes": "results/issue12_single_syllable_tone.md"}
json.dump(meta, open(f"{W}/pronunciada/data/prosody/tone_zh_isolated.json", "w"), indent=1, ensure_ascii=False)
