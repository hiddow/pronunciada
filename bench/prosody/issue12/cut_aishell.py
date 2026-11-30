"""Cut the last syllable of AISHELL-3 sentences (Apache-2.0) into standalone clips.
Alignment: the repo's Scorer("zh"); cut from the final syllable's first aligned phone - 30 ms to the
end of the file, 0.3 s of silence in front. Label = AISHELL-3's surface tone of the last character.
usage: python -I cut_aishell.py REPO n_shards shard"""
import sys, json, os
repo, n, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, repo)
import numpy as np, soundfile as sf
import pronunciada
from pronunciada.audio import load_audio
OUT = os.path.expanduser("~/.cache/pronunciada/issue12/a3cut")
recs = [json.loads(l) for l in open(os.path.expanduser("~/.cache/pronunciada/data/aishell3/manifest.jsonl"))]
recs = sorted(recs, key=lambda r: r["id"])[k::n]
sc = pronunciada.Scorer("zh")
man = open(f"{OUT}/manifest_{k}.jsonl", "w")
for i, r in enumerate(recs):
    lab = r["labels"]
    t = lab["tones"][-1]
    if t not in (1, 2, 3, 4):
        continue
    try:
        wav = load_audio(r["audio"])
        res = sc.score(wav, r["text"])
    except Exception as e:  # noqa: BLE001
        print("ERR", r["id"], e, flush=True); continue
    c = res._pronunciada
    ref, ev = c["ref"], c["ev"]
    if not ref.syllables or ref.syllables[-1].text != lab["hanzi"][-1]:
        continue
    s = ref.syllables[-1]
    sp = [(ev.slots[p].start_frame, ev.slots[p].end_frame) for p in range(*s.phones)]
    sp = [a for a, b in sp if b > a]
    if not sp:
        continue
    t0 = max(0.0, 0.02 * min(sp) + 0.03 - 0.03)
    seg = wav[int(t0 * 16000):]
    if len(seg) < 0.15 * 16000:
        continue
    out = np.concatenate([np.zeros(4800, np.float32), seg.astype(np.float32)])
    p = f"{OUT}/{r['id']}.wav"
    sf.write(p, out, 16000, subtype="PCM_16")
    man.write(json.dumps(dict(path=p, text=lab["hanzi"][-1], tone=t, engine="aishell3", voice=r["speaker"],
                              split="a3" + r["split"], src=r["id"], sent_tone_prob=res.words[-1].syllables[-1].tone_prob
                              if res.words and res.words[-1].syllables else None), ensure_ascii=False) + "\n")
    man.flush()
    if (i + 1) % 300 == 0:
        print(k, i + 1, flush=True)
print("done", k, flush=True)
