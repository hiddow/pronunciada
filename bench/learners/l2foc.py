"""L2FOC read-aloud (French and Italian): natives and learners reading the same dialogue.

    python -m bench.learners.l2foc fetch              # transcripts, alignments and audio (16 kHz FLAC)
    python -m bench.learners.l2foc build --lang fr    # items + test_fr.jsonl (also: it)

Source: B. M. De Paolis, L2FOC, ORTOLANG, https://repository.ortolang.fr/api/content/bianca-maria-de-paolis/v1/
(CC BY-SA). Groups: FRL1 (18 native French), FRL2 (18 Italian-speaking learners of French), ITL1 (16
native Italian), ITL2 (18 French-speaking learners of Italian). Every speaker reads one role of the
same dialogue, 18 turns. Design: results/prereg_2026-11-28.md, amendment 7.

Text rules
  1. A speaker's transcript (.txt) has one turn per paragraph: what was said, hesitations included.
     That text is the item's reference.
  2. A turn's time span comes from the corpus's automatic alignment. FRL1, FRL2 and ITL2 have a word
     tier (ORT-MAU): its words are consumed in order until their letters spell the turn's letters.
     Where the tier differs from the transcript by a word or two the best-matching stretch is taken
     (at least 80 % of the turn's letters). ITL1 was aligned with another tool and has a turn tier
     instead ("ortho", one interval per turn, with the turn's text): turns and texts come from it.
  3. A turn is given the number of the task turn it matches best (difflib ratio on lower-cased
     letters, in order); a turn with no match above 0.6 is dropped. Task turns: the paragraphs of the
     task text that the natives' transcripts follow.
  4. Kept: turns of at least 3 words.
Audio rules
  1. 16 kHz mono. The alignment often starts a turn early, in the silence before it, so a turn's span
     is tightened to the speech found inside it: `islands` marks stretches of 20 ms frames louder than
     max(95th percentile - 30 dB, 10th percentile + 10 dB), bridging pauses under 1 s, and the turn
     runs from the start of the first island whose middle lies in the alignment's span to the end of
     the last one. A turn with no such island is dropped. Then 0.3 s on each side, limited by the
     neighbouring islands.
  2. One gain per item to -20 dBFS (bench.learners.splloc.normalise).
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import unicodedata
from pathlib import Path

URL = "https://repository.ortolang.fr"
ROOT = "/api/content/bianca-maria-de-paolis/v1/Corpus RA Read Aloud"
GROUPS = {"fr": (("FRL1_RA", True), ("FRL2_RA", False)), "it": (("ITL1_RA", True), ("ITL2_RA", False))}
L1 = {"FRL1_RA": "french", "FRL2_RA": "italian", "ITL1_RA": "italian", "ITL2_RA": "french"}
TASK = {"fr": "FR Task Read Aloud.txt", "it": "IT Task Read Aloud.txt"}
MARGIN_S, MIN_WORDS, MIN_MATCH = 0.3, 3, 0.6
LICENCE = "L2FOC (De Paolis), ORTOLANG, CC BY-SA"


def base() -> Path:
    from bench.data.common import cache_root

    d = cache_root() / "data" / "learners-l2foc"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_text(p: Path) -> str:
    b = p.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            return b.decode(enc).replace("\r", "")
        except UnicodeError:
            continue
    raise ValueError(p)


def letters(s: str) -> str:
    """Lower-cased letters only (accents kept), for matching text against the alignment's words."""
    return "".join(c for c in unicodedata.normalize("NFC", s).lower() if c.isalpha())


def turns(txt: str) -> list[str]:
    """Paragraphs of a transcript; a transcript without blank lines has one turn per line."""
    parts = [" ".join(x.split()) for x in re.split(r"\n\s*\n", txt) if x.strip()]
    if len(parts) <= 2:
        parts = [" ".join(x.split()) for x in txt.split("\n") if x.strip()]
    return parts


def tier(textgrid: str, name: str) -> list[tuple[float, float, str]] | None:
    """(start s, end s, text) of the non-empty intervals of the tier `name`, None when it is absent."""
    for part in re.split(r"item \[\d+\]:", textgrid)[1:]:
        m = re.search(r'name = "([^"]*)"', part)
        if m and m.group(1) == name:
            return [(float(a), float(b), w.strip())
                    for a, b, w in re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', part) if w.strip()]
    return None


def ort_words(textgrid: str) -> list[tuple[float, float, str]]:
    """(start s, end s, word) of the word tier ORT-MAU."""
    out = tier(textgrid, "ORT-MAU")
    assert out is not None
    return out


def turn_spans(turn_list: list[str], words: list[tuple[float, float, str]]) -> list[tuple[int, int] | None]:
    """For every turn the (first, last) index into `words`: the stretch of the word tier whose letters
    match the turn's letters best, searched in order (the tier sometimes differs from the transcript by
    a word or two). None when less than 80 % of the turn's letters are found."""
    stream, owner = "", []
    for k, w in enumerate(words):
        t = letters(w[2])
        stream += t
        owner += [k] * len(t)
    spans, pos = [], 0
    for t in turn_list:
        want = letters(t)
        if not want:
            spans.append(None)
            continue
        window = stream[pos: pos + 2 * len(want) + 80]
        blocks = [b for b in difflib.SequenceMatcher(None, window, want, autojunk=False).get_matching_blocks() if b.size]
        if sum(b.size for b in blocks) < 0.8 * len(want):
            spans.append(None)
            continue
        a0, a1 = pos + blocks[0].a, pos + blocks[-1].a + blocks[-1].size
        spans.append((owner[a0], owner[a1 - 1]))
        pos = a1
    return spans


def native_turn_tier(textgrid: str, turn_list: list[str], task: list[str]) -> tuple[list[tuple[float, float, str]], list[str]]:
    """ITL1: (turn intervals, their texts). A turn is an interval of the tier "ortho" that contains
    spoken words of the tier "wrd"; its text is the tier's own, or, where the tier's text is empty,
    the transcript's turn at the same position (the task's turn when the transcript is not divided
    into the same number of turns). ([], []) when the tier has no text and neither source has the
    same number of turns: that speaker cannot be segmented and is left out."""
    all_iv = []
    for part in re.split(r"item \[\d+\]:", textgrid)[1:]:
        m = re.search(r'name = "([^"]*)"', part)
        if m and m.group(1) == "ortho":
            all_iv = [(float(a), float(b), w.strip())
                      for a, b, w in re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', part)]
    spoken = [(a, b) for a, b, w in (tier(textgrid, "wrd") or []) if not w.startswith("<")]
    iv = [x for x in all_iv if any(a >= x[0] - 1e-6 and b <= x[1] + 1e-6 for a, b in spoken)]
    texts = [w for _, _, w in iv]
    if any(not w for w in texts):
        src = turn_list if len(turn_list) == len(iv) else task
        if len(src) != len(iv):
            return [], []
        texts = [w or t for w, t in zip(texts, src)]
    return iv, texts


def islands(x, gap_s: float = 1.0, min_s: float = 0.25) -> list[tuple[float, float]]:
    """(start s, end s) of the stretches of speech in a recording (audio rule 1)."""
    import numpy as np

    hop = 320
    n = len(x) // hop
    e = 10 * np.log10((x[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1) + 1e-12)
    sp = e > max(np.percentile(e, 95) - 30.0, np.percentile(e, 10) + 10.0)
    g = int(round(gap_s / 0.02))
    out, i = [], 0
    while i < n:
        if not sp[i]:
            i += 1
            continue
        j = i
        while j < n and (sp[j] or sp[j: j + g].any()):
            j += 1
        if (j - i) * 0.02 >= min_s:
            out.append((i * 0.02, j * 0.02))
        i = j
    return out


def tighten(span: tuple[float, float], isl: list[tuple[float, float]]) -> tuple[float, float, int, int] | None:
    """The speech inside an alignment span: (start, end, first island, last island), or None."""
    inside = [k for k, (a, b) in enumerate(isl) if span[0] <= (a + b) / 2 <= span[1]]
    if not inside:
        return None
    return isl[inside[0]][0], isl[inside[-1]][1], inside[0], inside[-1]


def match_turns(turn_list: list[str], task: list[str]) -> list[int | None]:
    """Task turn number of every spoken turn (in order, best difflib ratio >= MIN_MATCH)."""
    out, lo = [], 0
    for t in turn_list:
        best, bi = 0.0, None
        for i in range(lo, len(task)):
            r = difflib.SequenceMatcher(None, letters(t), letters(task[i]), autojunk=False).ratio()
            if r > best:
                best, bi = r, i
        if bi is not None and best >= MIN_MATCH:
            out.append(bi)
            lo = bi + 1
        else:
            out.append(None)
    return out


def task_turns(lang: str) -> list[str]:
    """The task's turns for the role the speakers read: the task-text lines that the first native's
    transcript follows (the Italian task text lists both roles)."""
    raw = base() / "raw"
    lines = [" ".join(x.split()) for x in read_text(raw / TASK[lang]).split("\n") if x.strip()]
    g = GROUPS[lang][0][0]
    ref = turns(read_text(sorted((raw / g).glob("*.txt"))[0]))
    out = []
    for t in ref:
        best = max(lines, key=lambda ln: difflib.SequenceMatcher(None, letters(t), letters(ln), autojunk=False).ratio())
        out.append(best)
    return out


def fetch() -> None:
    import html
    import io
    import urllib.parse
    import urllib.request

    import soundfile as sf

    from pronunciada.audio import resample

    def get(path):
        req = urllib.request.Request(URL + urllib.parse.quote(path), headers={"User-Agent": "research-client"})
        return urllib.request.urlopen(req, timeout=300).read()

    def ls(path):
        t = get(path).decode("utf-8", "replace")
        rows = re.findall(r'<a href="(/api/content/[^"]+)">([^<]+)</a></td>\s*<td>([^<]*)</td>', t)
        return [(html.unescape(h), html.unescape(n), ty) for h, n, ty in rows if n != ".."]

    raw = base() / "raw"
    for h, n, ty in ls(ROOT):
        if "collection" not in ty:
            if not (raw / n).exists():
                (raw / n).write_bytes(get(h))
            continue
        (raw / n).mkdir(parents=True, exist_ok=True)
        for hh, nn, _ in ls(h):
            if nn.endswith((".txt", ".TextGrid")):
                if not (raw / n / nn).exists():
                    (raw / n / nn).write_bytes(get(hh))
            elif nn.endswith(".wav"):
                dst = raw / n / (nn[:-4] + ".flac")
                if dst.exists():
                    continue
                x, sr = sf.read(io.BytesIO(get(hh)), dtype="float32", always_2d=True)
                sf.write(dst, resample(x.mean(axis=1), sr), 16000, format="FLAC")
                print("got", n, nn, f"{len(x) / sr:.0f} s", flush=True)
    print("FETCH_DONE", {g: len(list((raw / g).glob("*.flac"))) for gs in GROUPS.values() for g, _ in gs}, flush=True)


def build(lang: str, write_audio: bool = True) -> dict:
    import soundfile as sf

    from bench.learners.splloc import normalise

    raw, task = base() / "raw", task_turns(lang)
    recs, info = [], {"lang": lang, "task_turns": len(task), "speakers": {}, "dropped": {}}
    for g, native in GROUPS[lang]:
        for txt in sorted((raw / g).glob("*.txt")):
            name = txt.stem                                   # e.g. FRL2_RA_anzsal
            tl = turns(read_text(txt))
            tg = read_text(txt.with_suffix(".TextGrid"))
            if tier(tg, "ORT-MAU") is not None:
                words = ort_words(tg)
                spans = turn_spans(tl, words)
            else:                                  # ITL1: a turn tier; the turns and their texts come from it
                words, tl = native_turn_tier(tg, tl, task)
                spans = [(i, i) for i in range(len(words))]
                if not words:
                    info["dropped"]["speaker_without_turn_text"] = info["dropped"].get("speaker_without_turn_text", 0) + 1
            ids = match_turns(tl, task)
            audio = raw / g / f"{name}.flac"
            x = sf.read(audio, dtype="float32")[0]
            isl = islands(x)
            kept = 0
            for k, (t, sp, tid) in enumerate(zip(tl, spans, ids)):
                tight = None if sp is None else tighten((words[sp[0]][0], words[sp[1]][1]), isl)
                why = ("no_alignment" if sp is None else "no_task_turn" if tid is None
                       else "short" if len(t.split()) < MIN_WORDS else "no_speech" if tight is None else None)
                if why:
                    info["dropped"][why] = info["dropped"].get(why, 0) + 1
                    continue
                s0, e0, i0, i1 = tight
                s = max(s0 - MARGIN_S, isl[i0 - 1][1] if i0 > 0 else 0.0)
                e = min(e0 + MARGIN_S, isl[i1 + 1][0] if i1 + 1 < len(isl) else len(x) / 16000)
                rid = f"l2foc-{lang}-{name.split('_')[0].lower()}-{name.split('_')[-1]}-{tid:02d}"
                rec = {"id": rid, "audio": str(base() / "items" / lang / f"{rid}.flac"), "lang": lang, "text": t,
                       "split": "test", "speaker": f"l2foc-{name.split('_')[0]}-{name.split('_')[-1]}", "dur": round(e - s, 3),
                       "labels": {"corpus": f"l2foc-{lang}", "native": native, "l1": L1[g], "group": g, "prompt": tid,
                                  "task_text": task[tid], "start_s": round(s, 3), "end_s": round(e, 3),
                                  "source_file": f"raw/{g}/{name}.txt"}}
                if write_audio:
                    cut = x[int(s * 16000): int(e * 16000)]
                    y, L, gain, capped, silent = normalise(cut)
                    rec["labels"].update(level_dbfs_before=round(L, 2), gain_db=round(gain, 2), peak_capped=capped, silent=silent)
                    Path(rec["audio"]).parent.mkdir(parents=True, exist_ok=True)
                    sf.write(rec["audio"], y, 16000, format="FLAC")
                recs.append(rec)
                kept += 1
            info["speakers"][name] = {"turns": len(tl), "kept": kept}
    ids = [r["id"] for r in recs]
    assert len(ids) == len(set(ids)), "duplicate item ids"
    (base() / f"test_{lang}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    info["items"] = len(recs)
    info["by_group"] = {g: {"speakers": len({r["speaker"] for r in recs if r["labels"]["group"] == g}),
                            "items": sum(r["labels"]["group"] == g for r in recs)} for g, _ in GROUPS[lang]}
    info["licence"] = LICENCE
    (base() / f"build_{lang}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--lang", choices=("fr", "it"))
    ap.add_argument("--no-audio", action="store_true", help="write the item list only (the recordings are still read)")
    a = ap.parse_args()
    if a.step == "fetch":
        return fetch()
    info = build(a.lang, write_audio=not a.no_audio)
    print(json.dumps({k: v for k, v in info.items() if k != "speakers"}, ensure_ascii=False), flush=True)
    odd = {k: v for k, v in info["speakers"].items() if v["kept"] < 15}
    if odd:
        print("speakers with fewer than 15 items:", odd, flush=True)


if __name__ == "__main__":
    main()
