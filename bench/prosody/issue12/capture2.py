"""Compact capture for one-syllable clips: shipped outputs, the tone model's probabilities at each
register offset, and the F0 / voicing / energy track around the syllable.
usage: python -I capture2.py REPO manifest.jsonl out.pkl [n_shards shard]"""
import sys, json, pickle
repo, man, outp = sys.argv[1:4]
sys.path.insert(0, repo)
import numpy as np
import pronunciada
from pronunciada import prosody as PR
from pronunciada.prosody import features as F
cap = {}
orig = PR.ProsodyScorer.score
def spy(self, wav, ref, evidence, track=None, embeddings=None):
    cap["x"] = (wav, ref, evidence, track, embeddings)
    return orig(self, wav, ref, evidence, track=track, embeddings=embeddings)
PR.ProsodyScorer.score = spy
sc = pronunciada.Scorer("zh")
ps = sc.prosody
recs = [json.loads(l) for l in open(man) if l.strip()]
if len(sys.argv) > 5:
    n, k = int(sys.argv[4]), int(sys.argv[5]); recs = recs[k::n]
out = []
for i, r in enumerate(recs):
    cap.clear()
    try:
        res = sc.score(r["path"], r["text"])
    except Exception as e:  # noqa: BLE001
        out.append(dict(rec=r, err=str(e))); continue
    syl = [s for w in res.words for s in w.syllables]
    d = dict(rec=r, n_syl=len(syl), sounds=[w.sounds_prob for w in res.words],
             shipped=[dict(exp=s.tone_expected, heard=s.tone_heard, tp=s.tone_prob, prob=s.prob) for s in syl])
    x = cap.get("x")
    if x is not None and len(syl) == 1:
        wav, ref, ev, tr, emb = x
        spans = PR._phone_spans(ev)
        base = F.frame_features(tr)
        wins = F.syllable_windows(ref, spans, len(base))
        zf = ps.zemb_frames(ref, spans, wins, emb, len(base))
        idx = [0] if ref.syllables[0].tone is not None else []
        Ps = []
        if idx:
            for f in PR.isolated_variants(base):
                ff = np.concatenate([ps.extend_features(f, wav), zf], 1)
                Ps.append(ps._tone_probs(ff, wins, ref, idx)[0])
        w = wins[0]
        lo, hi = max(0, w.start - 30), min(len(base), w.end + 60)
        d.update(P_off=np.array(Ps, np.float32), win=(w.start, w.end, w.nuc_start, w.nuc_end), seg=(lo, hi),
                 f0=tr.f0[lo:hi].astype(np.float32), voiced=tr.voiced[lo:hi].copy(),
                 voicing=tr.voicing[lo:hi].astype(np.float32), energy=tr.energy_db[lo:hi].astype(np.float32),
                 exp=ref.syllables[0].tone, alts=list(ref.syllables[0].tone_alts))
    out.append(d)
    if (i + 1) % 500 == 0: print(i + 1, flush=True)
pickle.dump(out, open(outp, "wb"))
print("done", len(out), flush=True)
