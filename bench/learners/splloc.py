"""SPLLOC2 picture stories (SLABank / TalkBank, doi:10.21415/T5RG7C): Spanish told by native speakers
and by English-speaking learners (Year 10, Year 13, undergraduates), the same two stories for all.

    python -m bench.learners.splloc             # build items + test.jsonl from the fetched data

Data preparation only (pre-registration results/prereg_2026-11-28_draft.md, section 1). TalkBank
data is CC BY-NC-SA 4.0: evaluation only, never sent to a cloud service, never redistributed;
everything stays under $PRONUNCIADA_CACHE/data/learners-splloc/ (fetched by splloc_fetch.py).

Items: every participant utterance of the Cat and Hermanas stories that has a time bullet, lasts
1 s to 20 s (bullet times, inclusive) and has at least 3 words after cleaning (clean_line below).
Investigator tiers are excluded. Each item is cut from the speaker's recording with 0.15 s of
margin on each side (clamped to the file) and level-normalised; see Audio rules. The item id is
``splloc2-<stem>-<k>`` with k the 0-based index of the utterance among the participant's main-tier
utterances of the file (before any filtering), so ids do not move when the rules change.

Text rules (fixed 2026-11-28, before any scoring; clean_line implements them in this order):
  Drop the utterance when it has
    1. a standalone xxx, yyy or www token (speech in the audio that is not in the text);
       ``Na(xxx)`` is NOT dropped: the bracketed part was not said, the fragment "Na" stays (rule 12);
    2. an ``[- lang]`` precode (the utterance is in another language);
    3. an ``[^ ...]`` insertion (material in another language);
    4. a word marked ``@s`` (non-Spanish word), ``@x`` (excluded word) or ``@l`` (a letter);
    5. nothing left after the rules below, or (item rule) fewer than 3 words, a bullet span under
       1 s or over 20 s, or no time bullet at all.
  Otherwise, to keep what was said:
    6. ``[: target]`` replacements: the form said (before the bracket) is kept, the target removed;
    7. every other ``[...]`` annotation is removed: [/] [//] [*] [?] [% ...] [= ...] [<] [>] [+ ...];
       retraced and repeated words stay (they were spoken);
    8. ``<`` ``>`` scoping marks removed, their words kept;
    9. ``&-filler``, ``&=event``, ``&~nonword``, ``&+fragment`` removed;
   10. pauses ``(.)`` ``(..)`` ``(...)`` removed; linkers and terminators starting with ``+``
       (``+/.`` ``+...`` ``+,`` ``+"`` ``+"/.`` ...) removed; ``0word`` (omitted word) removed;
   11. ``@n`` / ``@c`` / any other @marker stripped from its word;
   12. the not-said part of a shortening in parentheses removed (``sal(ió)`` -> ``sal``,
       ``(desper)taba`` -> ``taba``, ``Na(xxx)`` -> ``Na``);
   13. ``+`` and ``_`` inside a word become spaces; lengthening ``:`` inside a word removed;
   14. terminators . ? ! and the CHAT intonation marks removed;
   15. fillers written without ``&`` removed as whole tokens, case-insensitive:
       euh eh em ehm uh um mm hm er erm ah (real words such as okey, bueno, pues stay).

Audio rules (fixed 2026-11-28, before any scoring; write_file_items implements them):
    1. Every item (natives and learners alike) is cut from the plain 16 kHz recording
       ({stem}.flac; for learners the copy WITHOUT the MP3 step), bullet span +- 0.15 s.
       Level L = 95th percentile of the RMS of 25 ms frames (dBFS). One gain per item brings L to
       -20 dBFS, reduced if needed so that the sample peak stays at or below -1 dBFS (no limiter, no
       compression, no per-frame gain). Items with L below -70 dBFS (silence) get no gain.
    2. Natives: the normalised cut is the item audio.
    3. Learners: the item audio (primary) is the normalised cut passed through the natives' MP3
       coding (ffmpeg -ac 2 -ar 44100 -c:a libmp3lame -b:a 128k, decoded back to 16 kHz mono and
       trimmed / padded to the cut's length). The coding lowers the level by about 0.4 dB, so L is
       measured again on the decoded audio and one small corrective gain brings it back to
       -20.0 dBFS like the natives (same -1 dBFS peak cap). labels.audio_unequalised is the
       normalised cut without the MP3 step (secondary analysis).
    4. labels.level_dbfs_before, labels.gain_db, labels.gain_after_mp3_db (learners),
       labels.peak_capped (either gain limited by the peak cap) and labels.silent record it.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from bench.data.common import cache_root
from bench.learners import make_record, write_jsonl

CORPUS = "splloc2"
TASKS = ("Cat", "Hermanas")
GROUPS = ("Native", "10", "13", "UG")
MIN_S, MAX_S, MIN_WORDS, MARGIN_S = 1.0, 20.0, 3, 0.15
OVERLAP_S = 0.3
LICENCE = "TalkBank SLABank SPLLOC2, CC BY-NC-SA 4.0; evaluation only, not redistributed."


def base() -> Path:
    return cache_root() / "data" / "learners-splloc"


# ---------------------------------------------------------------------------- CHAT parsing

BULLET = re.compile(r"\x15(\d+)_(\d+)\x15")


@dataclass
class Utt:
    speaker: str          # tier code, e.g. C01
    text: str             # main-tier text without the bullet (continuation lines joined)
    start_ms: int | None
    end_ms: int | None


def parse_chat(txt: str) -> tuple[list[str], list[str], list[Utt]]:
    """(participant codes, other codes, main-tier utterances in file order). Lines starting with a
    tab continue the previous line; dependent tiers (%...) and headers are kept out of the text."""
    lines: list[str] = []
    for ln in txt.replace("\r\n", "\n").split("\n"):
        if ln.startswith("\t") and lines:
            lines[-1] += " " + ln.strip()
        else:
            lines.append(ln)
    part, other = [], []
    utts = []
    for ln in lines:
        if ln.startswith("@Participants:"):
            for item in ln.split(":", 1)[1].split(","):
                f = item.split()
                if f:
                    (part if f[-1] == "Participant" else other).append(f[0])
        elif ln.startswith("*") and ":" in ln:
            spk, body = ln[1:].split(":", 1)
            m = BULLET.search(body)
            s, e = (int(m.group(1)), int(m.group(2))) if m else (None, None)
            utts.append(Utt(spk.strip(), BULLET.sub(" ", body).strip(), s, e))
    return part, other, utts


# ---------------------------------------------------------------------------- cleaning

UNINTELLIGIBLE = re.compile(r"(?<![\w(])(xxx|yyy|www)(?![\w)])")
FILLERS = frozenset("euh eh em ehm uh um mm hm er erm ah".split())


def clean_line(text: str) -> tuple[str | None, str, list[str]]:
    """(cleaned text or None, drop reason or "", CHAT codes seen); the module docstring lists the rules."""
    codes = []
    t = text
    if UNINTELLIGIBLE.search(t):
        return None, "unintelligible (xxx/yyy/www)", ["xxx"]
    if re.search(r"\[- *\w+\]", t):
        return None, "non-Spanish utterance ([- lang] precode)", ["[- lang]"]
    if re.search(r"\[\^", t):
        return None, "insertion in another language ([^ ...])", ["[^ ...]"]
    if re.search(r"@s\b|@s[:$]", t):
        return None, "non-Spanish word (@s)", ["@s"]
    if re.search(r"@x\b", t):
        return None, "excluded / foreign word (@x)", ["@x"]
    if re.search(r"@l\b", t):
        return None, "letter (@l)", ["@l"]
    # replacements: keep the form actually said (the word or <group> before [: ...])
    if "[:" in t:
        codes.append("[: ...]")
    t = re.sub(r"\[:[^\]]*\]", " ", t)
    for m in re.finditer(r"\[([^\]]*)\]", t):
        k = m.group(1).strip()
        codes.append("[" + (k.split()[0] if k else "") + ("..." if " " in k else "") + "]")
    t = re.sub(r"\[[^\]]*\]", " ", t)
    if "<" in t or ">" in t:
        codes.append("<...>")
    t = t.replace("<", " ").replace(">", " ")
    for m in re.finditer(r"&[-=~+*]?\S*", t):
        codes.append("&" + (m.group(0)[1] if len(m.group(0)) > 1 and not m.group(0)[1].isalnum() else ""))
    t = re.sub(r"&\S*", " ", t)
    t = re.sub(r"\(\.+\)", " ", t)
    t = re.sub(r"(?<!\S)\+\S*", " ", t)                       # +/. +, +" +... etc (token-initial)
    t = re.sub(r"(?<!\S)0\S+", " ", t)                        # omitted word
    if re.search(r"@\w", t):
        codes.append("@" + re.search(r"@(\w)", t).group(1))
    t = re.sub(r"@[\w:$]+", "", t)
    if re.search(r"\w\(|\)\w|\(\w", t):
        codes.append("(shortening)")
    t = re.sub(r"\([^)\s]*\)", "", t)                        # not-said part of a shortening
    t = re.sub(r"(?<=\w)[+_](?=\w)", " ", t)
    t = re.sub(r"(?<=\w):", "", t)                            # lengthening
    t = re.sub(r"(?<!\S)[.?!]+(?!\S)", " ", t)                # terminators
    t = re.sub(r"[‡„↑↓≈≋∬⌈⌉]", " ", t)
    words = t.split()
    kept = [w for w in words if w.lower() not in FILLERS]
    if len(kept) != len(words):
        codes.append("filler without &")
    t = " ".join(kept)
    if not t:
        return None, "nothing left after cleaning", codes
    return t, "", codes


# ---------------------------------------------------------------------------- build

def files():
    for task in TASKS:
        for grp in GROUPS:
            for p in sorted((base() / "raw" / "SPLLOC2" / task / grp).glob("*.cha")):
                yield task, grp, p


def cut(x, sr: int, s_ms: int, e_ms: int):
    a = max(0, int(round((s_ms / 1000 - MARGIN_S) * sr)))
    b = min(len(x), int(round((e_ms / 1000 + MARGIN_S) * sr)))
    return x[a:b]


FRAME = 400                    # 25 ms at 16 kHz
TARGET_DBFS, PEAK_DBFS, SILENCE_DBFS = -20.0, -1.0, -70.0
MP3 = ("-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "128k")


def frame_db(x):
    """dBFS of the RMS of consecutive 25 ms frames (a trailing partial frame is ignored)."""
    import numpy as np

    n = len(x) // FRAME * FRAME
    f = np.asarray(x[:n], np.float64).reshape(-1, FRAME)
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-12)


def level_db(x) -> float:
    """Audio rule 1: the item level L = 95th percentile of the 25 ms frame RMS, in dBFS."""
    import numpy as np

    return float(np.percentile(frame_db(x), 95))


def normalise(x):
    """(gained audio, L before, gain dB, peak-capped?, silent?): one gain so that L = -20 dBFS,
    reduced so that the sample peak stays at or below -1 dBFS; no gain when L < -70 dBFS."""
    import numpy as np

    L = level_db(x)
    if L < SILENCE_DBFS:
        return x, L, 0.0, False, True
    g = TARGET_DBFS - L
    peak = float(np.abs(x).max())
    capped = False
    if peak > 0 and 20 * np.log10(peak) + g > PEAK_DBFS:
        g, capped = PEAK_DBFS - 20 * np.log10(peak), True
    return (x * 10 ** (g / 20)).astype(np.float32), L, float(g), capped, False


def mp3_roundtrip(x, tmpdir: Path):
    """Audio rule 3: the natives' MP3 coding (128 kb/s, 44.1 kHz stereo) and back to 16 kHz mono,
    trimmed / zero-padded to the input length."""
    import subprocess
    import tempfile

    import numpy as np
    import soundfile as sf

    with tempfile.TemporaryDirectory(dir=str(tmpdir)) as td:
        wav, mp3 = Path(td) / "in.wav", Path(td) / "c.mp3"
        sf.write(str(wav), x, 16000, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), *MP3, str(mp3)], check=True)
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp3), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                             check=True, capture_output=True).stdout
    y = np.frombuffer(out, np.float32).copy()
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


def write_file_items(key, recs) -> None:
    """Cut, normalise and write every item of one recording (labels are filled in place)."""
    import numpy as np
    import soundfile as sf

    from bench.data.common import write_flac

    task, grp, stem = key
    src = base() / "audio" / "SPLLOC2" / task / grp / f"{stem}.flac"
    x, sr = sf.read(str(src), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    assert sr == 16000, src
    tmp = base() / "tmp"
    tmp.mkdir(exist_ok=True)
    for r in recs:
        lab = r["labels"]
        c = cut(x, sr, lab["start_ms"], lab["end_ms"])
        y, L, g, capped, silent = normalise(c)
        lab.update(level_dbfs_before=round(L, 2), gain_db=round(g, 2), peak_capped=capped, silent=silent)
        dst = Path(r["audio"])
        if lab["native"]:
            r["dur"] = round(write_flac(dst, y, sr), 3)
        else:
            du = dst.with_name(dst.name.replace(".flac", ".unequalised.flac"))
            write_flac(du, y, sr)
            lab["audio_unequalised"] = str(du.resolve())
            z = mp3_roundtrip(y, tmp)
            z2, _, g2, capped2, _ = normalise(z) if not silent else (z, 0.0, 0.0, False, True)
            lab.update(gain_after_mp3_db=round(g2, 2), peak_capped=capped or capped2)
            r["dur"] = round(write_flac(dst, np.clip(z2, -1, 1), sr), 3)


def build(write_audio: bool = True, show: int = 40) -> dict:
    out_items = base() / "items"
    recs, drops, codes = [], Counter(), Counter()
    pairs, overlaps = [], defaultdict(lambda: [0, 0])
    spk_groups = defaultdict(set)
    jobs = defaultdict(list)
    for task, grp, p in files():
        stem = p.stem
        sid = stem[1:3]
        spk_groups[sid].add(grp)
        part, other, utts = parse_chat(p.read_text(encoding="utf-8"))
        inv = [(u.start_ms, u.end_ms) for u in utts if u.speaker in other and u.start_ms is not None]
        mine = [u for u in utts if u.speaker in part]
        adir = base() / "audio" / "SPLLOC2" / task / grp
        native = grp == "Native"
        prim = adir / f"{stem}.flac"            # the plain recording; see Audio rules
        for k, u in enumerate(mine):
            if u.start_ms is None:
                drops["no time bullet"] += 1
                continue
            clean, why, cs = clean_line(u.text)
            codes.update(cs)
            if clean is None:
                drops[why] += 1
                continue
            pairs.append((u.text, clean))
            d = (u.end_ms - u.start_ms) / 1000
            if d < MIN_S:
                drops["shorter than 1 s"] += 1
                continue
            if d > MAX_S:
                drops["longer than 20 s"] += 1
                continue
            if len(clean.split()) < MIN_WORDS:
                drops["fewer than 3 words"] += 1
                continue
            ov = sum(max(0, min(u.end_ms, e) - max(u.start_ms, s)) for s, e in inv) / 1000
            rid = f"{CORPUS}-{stem}-{k}"
            dst = out_items / task / grp / f"{rid}.flac"
            lab = {"corpus": CORPUS, "native": native, "l1": "spanish" if native else "english",
                   "group": grp, "task": task, "start_ms": u.start_ms, "end_ms": u.end_ms,
                   "source_file": str(p.relative_to(base())), "source_audio": str(prim.relative_to(base())),
                   "investigator_overlap_s": round(ov, 3), "raw_text": u.text}
            dur = d + 2 * MARGIN_S          # replaced by the cut's length when the audio is written
            o = overlaps[grp]
            o[0] += 1
            o[1] += ov > OVERLAP_S
            rec = make_record(rid, dst, "es", clean, "test", f"{CORPUS}-{sid}", dur, lab)
            recs.append(rec)
            jobs[(task, grp, stem)].append(rec)
    if write_audio:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(4) as ex:
            for f in [ex.submit(write_file_items, k, v) for k, v in jobs.items()]:
                f.result()
        for r in recs:
            if "gain_db" not in r["labels"]:
                raise RuntimeError(f"no audio written for {r['id']}")
    n = write_jsonl(base() / "test.jsonl", recs)
    rng = random.Random(28)
    summary = {"items": n, "drops": dict(drops.most_common()), "codes": dict(codes.most_common()),
               "overlap_share": {g: [v[1], v[0], round(v[1] / max(v[0], 1), 3)] for g, v in overlaps.items()},
               "speakers_in_two_groups": sorted(s for s, g in spk_groups.items() if len(g) > 1),
               "examples": rng.sample(pairs, min(show, len(pairs)))}
    (base() / "build.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "examples"} |
                                                  {"licence": LICENCE}, indent=1, ensure_ascii=False))
    return summary


def table(recs: list[dict]) -> str:
    g = defaultdict(list)
    for r in recs:
        g[(r["labels"]["group"], r["labels"]["task"])].append(r)
        g[(r["labels"]["group"], "both")].append(r)
    rows = ["| group | task | speakers | items | minutes | mean item s | mean words |", "|---|---|---:|---:|---:|---:|---:|"]
    for grp in GROUPS:
        for task in (*TASKS, "both"):
            v = g.get((grp, task), [])
            if v:
                rows.append(f"| {grp} | {task} | {len({r['speaker'] for r in v})} | {len(v)} | "
                            f"{sum(r['dur'] for r in v) / 60:.1f} | {sum(r['dur'] for r in v) / len(v):.2f} | "
                            f"{sum(len(r['text'].split()) for r in v) / len(v):.1f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    s = build(write_audio="--no-audio" not in sys.argv)
    for a, b in s.pop("examples"):
        print(f"- {a!r}\n  -> {b!r}")
    print(json.dumps(s, indent=1, ensure_ascii=False))
    print(table([json.loads(ln) for ln in open(base() / "test.jsonl", encoding="utf-8")]))
