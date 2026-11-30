"""Pick single-character zh-CN Common Voice 22.0 clips (CC0) from other.tsv shards 14-15, balanced:
<= 250 per character, <= 1 per speaker per character; speaker-hash split dev / test (fixed now,
before any scoring). Then stream the shards and keep only the picked mp3s."""
import csv, collections, hashlib, json, random, sys, tarfile, urllib.request
from pathlib import Path
csv.field_size_limit(10**9)
TONE = {"一": 1, "三": 1, "七": 1, "八": 1, "零": 2, "五": 3, "九": 3, "否": 3, "二": 4, "四": 4, "六": 4, "是": 4}
SHARDS = tuple(int(x) for x in sys.argv[1].split(","))
CAP = int(sys.argv[2])
OUTMAN = sys.argv[3]
PREV = set(json.loads(l)["path"] for l in open("manifest.jsonl")) if Path("manifest.jsonl").exists() and OUTMAN != "manifest.jsonl" else set()
rows = list(csv.DictReader(open("other.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE))
cand = [(i, r) for i, r in enumerate(rows) if i // 40000 in SHARDS and r["sentence"].strip("。！？.!?，, ") in TONE]
random.Random(20261130).shuffle(cand)
seen, per, pick = set(), collections.Counter(), []
for i, r in cand:
    ch = r["sentence"].strip("。！？.!?，, ")
    if str(Path("mp3").resolve() / r["path"]) in PREV: continue
    if (r["client_id"], ch) in seen or per[ch] >= CAP: continue
    seen.add((r["client_id"], ch)); per[ch] += 1
    split = "dev" if int(hashlib.sha1(r["client_id"].encode()).hexdigest(), 16) % 2 == 0 else "test"
    pick.append(dict(path=str(Path("mp3").resolve() / r["path"]), text=ch, tone=TONE[ch], engine="cv", voice=r["client_id"][:12],
                     split=split, shard=i // 40000, gender=r["gender"], accents=r["accents"], age=r["age"]))
print(len(pick), dict(per))
want = {Path(p["path"]).name: p for p in pick}
Path("mp3").mkdir(exist_ok=True)
H = "https://huggingface.co/datasets/fsicoli/common_voice_22_0/resolve/ae911de250fe9375d08e2daa2105b671d659d446/audio/zh-CN/other"
got = 0
for sh in SHARDS:
    with urllib.request.urlopen(f"{H}/zh-CN_other_{sh}.tar") as resp:
        with tarfile.open(fileobj=resp, mode="r|*") as tf:
            for m in tf:
                n = Path(m.name).name
                if n in want and m.isfile() and n.endswith(".mp3"):
                    data = tf.extractfile(m).read()
                    (Path("mp3") / n).write_bytes(data); got += 1
    print("shard", sh, "got", got, flush=True)
kept = [p for p in pick if Path(p["path"]).exists()]
Path(OUTMAN).write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in kept))
print("kept", len(kept), collections.Counter((p["split"], p["tone"]) for p in kept))
