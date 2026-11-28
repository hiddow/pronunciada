"""L3HK: spoken narratives (frog story) of Hong Kong learners of French, German and Spanish, with
nativeness ratings (Kang, Yip, Matthews & Wong 2023, Scientific Data 10, 183,
doi:10.1038/s41597-023-02090-6; OSF https://osf.io/djc69/, CC BY 4.0).

    python -m bench.learners.l3hk speakers                                   # spreadsheet -> raw/speakers.json
    python -m bench.learners.l3hk build --lang fr|de|es --audio DIR [--no-audio]

Data preparation only (no scoring). Everything is read from and written to
$PRONUNCIADA_CACHE/data/learners-l3hk/: raw/Transcript/*.cha, raw/audio_index.json,
raw/ngl_scidata_data.xlsx (converted once by ``speakers``, so a build needs no Excel reader);
the audio (mono 16-bit 44.1 kHz WAV) is read from --audio DIR by the basename of the
audio_index "path". Output: items/<lang>/*.flac (16 kHz mono), test_<lang>.jsonl,
build_<lang>.json. Needs numpy, soundfile and the repo only (no ffmpeg, no scipy).

Speakers: the language is that of the recording (audio_index). Excluded: speakers without a
nativeness_ave rating; a speaker whose spreadsheet row names another language than the recording
(NGL.17.0053); recordings whose audio_index notes report a bullet / duration mismatch; and, when
the audio is read, any recording whose last bullet among its text-eligible utterances ends more
than 1 s after the end of the audio. Recordings with date or naming notes are kept.

Text rules (fixed 2026-11-28, before any scoring; clean_line implements them in this order).
Only the learner speaks (tier *SUB); continuation lines (starting with a tab) are joined first.
  Drop the utterance when it has
    1. no time bullet; a standalone xxx, yyy or www; a word with ``@s`` in any form (``word@s``,
       ``word@s:pos``, ``word@s.d``, ``word@:s:det``); a ``[^ lang: ...]`` insertion; ``@x`` or ``@l``;
    2. (item rule) fewer than 3 words after the rules below.
  Otherwise, to keep what was said:
    3. bullets, terminators and linkers (``+"`` ``+"/.`` ``+...`` ``+,`` ``+/.`` ...), curly and straight
       quotes, the punctuation , ; . ! ? ¡ ¿ (also when attached to a word) and a free-standing : removed;
    4. ``[* ...]`` error codes (also ``[* pn, target]``) removed, the learner's form before them kept;
       ``[+ ...]`` postcodes, ``[/]`` ``[//]`` ``[///]`` (retraced words stay), ``[?]`` ``[>]`` ``[<]``
       ``[% ...]`` ``[= ...]`` and any other ``[...]`` annotation removed;
    5. ``<`` ``>`` scope marks removed, their words kept; pauses ``(.)`` ``(..)`` ``(...)`` removed;
       ``0word`` omissions (also ``0utt``) removed; ``&-`` ``&=`` ``&~`` ``&+`` items removed;
    6. a bare ``&word`` (L3HK: a cut-off or mispronounced attempt, e.g. ``&lana``) is KEPT without the
       ``&`` (it was spoken; ``&&word`` likewise);
    7. ``@n`` (and any other remaining @marker) stripped from its word; lengthening ``:`` inside a
       word removed;
    8. shortenings keep the spoken part only: ``klein(e)`` -> ``klein``, ``(wor)d`` -> ``d``;
    9. fillers removed as whole tokens, case-insensitive: euh eh em ehm uh um mm hm hmm erm ah ahm;
       German also aeh aehm äh ähm; French also hum; "er" in French and Spanish only (a German
       pronoun) and "um" not in German (a German preposition); "oh" is kept.

Audio rules (fixed 2026-11-28, before any scoring; trim_span / build implement them):
    1. The recording is read with soundfile, averaged to mono and resampled to 16 kHz
       (pronunciada.audio.resample, numpy only). Each item starts as its bullet span.
    2. Leading and trailing silence is trimmed so that 0.3 s remains before the first and after the
       last speech frame (never extending beyond the bullet span): frames of 25 ms; a frame is speech
       when its RMS is within 35 dB of the span's 95th-percentile frame RMS (the level L of splloc).
    3. The trimmed item must last 2 s to 30 s inclusive (drop reasons "too short" / "too long").
       With --no-audio the untrimmed bullet span is used instead (an approximation for counts).
    4. One gain per item so that L = -20 dBFS, reduced so that the sample peak stays at or below
       -1 dBFS (bench.learners.splloc.normalise, the same function as SPLLOC2); no MP3 step (all
       L3HK audio is WAV).
Selection: a speaker needs at least 3 eligible items; at most 12 per speaker: when more are
eligible, the 12 evenly spaced over them in recording order (indices round(k*(n-1)/11), k=0..11,
deduplicated). Item id: l3hk-<lang>-<speaker id, dots -> '-'>-<index of the *SUB line in the file>.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from bench.data.common import cache_root
from bench.learners import make_record, write_jsonl
from bench.learners.splloc import BULLET, frame_db, normalise

LICENCE = ("L3HK (Kang et al. 2023, doi:10.1038/s41597-023-02090-6), OSF https://osf.io/djc69/, CC BY 4.0. "
           "Used for held-out evaluation.")
LANGS = {"fr": "french", "de": "german", "es": "spanish"}
SHEET_LANG = {"FREN": "french", "GERM": "german", "SPAN": "spanish"}
MIN_S, MAX_S, MIN_WORDS, PAD_S, SPEECH_DB = 2.0, 30.0, 3, 0.3, 35.0
MIN_ITEMS, MAX_ITEMS = 3, 12
SR = 16000
FRAME = 400
BAD_NOTE = "last transcript bullet ends after the audio end"

FILLERS_ALL = {"euh", "eh", "em", "ehm", "uh", "um", "mm", "hm", "hmm", "erm", "ah", "ahm"}
# German keeps "er" (the pronoun) and "um" (the preposition, "um ... zu"): they are words there
FILLERS = {"fr": FILLERS_ALL | {"hum", "er"}, "de": (FILLERS_ALL - {"um"}) | {"aeh", "aehm", "äh", "ähm"},
           "es": FILLERS_ALL | {"er"}}



def part(speaker: str) -> str:
    """"fit" for about a third of the learners, "test" for the others: a fixed rule over the speaker id
    (results/prereg_2026-11-28.md, amendment 4). The fitting part may be used to fit Pronunciada's
    sentence scores for French, German and Spanish; every published L3HK figure is on the test part."""
    import hashlib

    h = hashlib.sha256(("l3hk-split-v1:" + str(speaker)).encode("utf-8")).hexdigest()
    return "fit" if int(h, 16) % 3 == 0 else "test"


def base() -> Path:
    return cache_root() / "data" / "learners-l3hk"


# ---------------------------------------------------------------------------- spreadsheet

def read_xlsx(path: Path) -> dict[str, list[dict]]:
    """Every sheet as a list of {column letter: cell text} rows (stdlib zip + xml only)."""
    import xml.etree.ElementTree as ET
    import zipfile

    m = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{m}si"):
            ss.append("".join(t.text or "" for t in si.iter(f"{m}t")))
    rmap = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    out = {}
    for s in ET.fromstring(z.read("xl/workbook.xml")).find(f"{m}sheets"):
        tgt = rmap[s.get(rel)].lstrip("/")
        tgt = tgt if tgt.startswith("xl/") else "xl/" + tgt
        rows = []
        for row in ET.fromstring(z.read(tgt)).iter(f"{m}row"):
            vals = {}
            for c in row.findall(f"{m}c"):
                col = re.match(r"[A-Z]+", c.get("r")).group(0)
                v = c.find(f"{m}v")
                if c.get("t") == "s" and v is not None:
                    vals[col] = ss[int(v.text)]
                elif c.get("t") == "inlineStr":
                    vals[col] = "".join(x.text or "" for x in c.iter(f"{m}t"))
                else:
                    vals[col] = v.text if v is not None else None
            rows.append(vals)
        out[s.get("name")] = rows
    return out


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def speakers_json() -> dict:
    rows = read_xlsx(base() / "raw" / "ngl_scidata_data.xlsx")
    sheet = next(iter(rows.values()))
    hdr = sheet[0]
    named = [{hdr[k]: v for k, v in r.items() if k in hdr} for r in sheet[1:] if r.get("A")]
    out = {}
    for r in named:
        out[r["Participant"]] = {
            "language": SHEET_LANG.get(r.get("Language"), r.get("Language")),
            "nativeness_ave": _num(r.get("nativeness_ave")), "level": r.get("Level"),
            "nativeT": r.get("nativeT"), "immersion": r.get("Immersion"), "term": r.get("Term"), "row": r}
    p = base() / "raw" / "speakers.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    return out


# ---------------------------------------------------------------------------- CHAT

def parse_sub(txt: str) -> list[tuple[str, int | None, int | None]]:
    """(text without bullet, start_ms, end_ms) of every *SUB main-tier line, continuations joined."""
    lines: list[str] = []
    for ln in txt.replace("\r\n", "\n").split("\n"):
        if ln.startswith("\t") and lines:
            lines[-1] += " " + ln.strip()
        else:
            lines.append(ln)
    out = []
    for ln in lines:
        if ln.startswith("*SUB:"):
            body = ln.split(":", 1)[1]
            m = BULLET.search(body)
            s, e = (int(m.group(1)), int(m.group(2))) if m else (None, None)
            out.append((" ".join(BULLET.sub(" ", body).split()), s, e))
    return out


UNINTELLIGIBLE = re.compile(r"(?<![\w(&])(xxx|yyy|www)(?![\w)])")


def clean_line(text: str, lang: str) -> tuple[str | None, str]:
    """(cleaned text or None, drop reason or ""); the module docstring lists the rules."""
    t = text
    if UNINTELLIGIBLE.search(t):
        return None, "unintelligible (xxx/yyy/www)"
    if re.search(r"@:?s(?![a-z])", t):
        return None, "non-target word (@s)"
    if "[^" in t:
        return None, "insertion in another language ([^ ...])"
    if re.search(r"@[xl](?![a-z])", t):
        return None, "@x / @l"
    t = re.sub(r"\[[^\]]*\]", " ", t)                       # [* ...] [+ ...] [/] [//] [///] [?] [>] ...
    t = re.sub(r"(?<!\S)\+\S*", " ", t)                     # +" +"/. +... +, +/. (before the quotes go)
    t = re.sub(r"[<>“”„\"«»]", " ", t)
    t = re.sub(r"\(\.+\)", " ", t)
    t = re.sub(r"(?<!\S)0\S+", " ", t)                      # 0word, 0utt
    t = re.sub(r"(?<!\S)&[-=~+*]\S*", " ", t)               # &-eh &=laughs &~ &+
    t = re.sub(r"(?<!\S)&+(?=\w)", "", t)                   # bare &word: keep the word
    t = re.sub(r"@[\w:$.;]*", "", t)                        # @n and any other remaining marker
    t = re.sub(r"\([^()\s]*\)", "", t)                      # shortenings: not-said part
    t = re.sub(r"(?<=\w):+", "", t)                          # lengthening (also word-final, so::)
    t = re.sub(r"[,;.!?¡¿]", " ", t)
    t = re.sub(r"(?<!\S):(?!\S)", " ", t)                    # a free-standing colon
    words = [w for w in t.split() if w.lower() not in FILLERS[lang]]
    if not words:
        return None, "nothing left after cleaning"
    return " ".join(words), ""


# ---------------------------------------------------------------------------- audio

def trim_span(x, s: int, e: int) -> tuple[int, int]:
    """Audio rule 2 on samples [s, e) of a 16 kHz signal: (start, end) samples after trimming."""
    import numpy as np

    seg = x[s:e]
    if len(seg) < FRAME:
        return s, e
    fd = frame_db(seg)
    speech = np.flatnonzero(fd >= np.percentile(fd, 95) - SPEECH_DB)
    if not len(speech):
        return s, e
    pad = int(PAD_S * SR)
    a = max(s, s + int(speech[0]) * FRAME - pad)
    b = min(e, s + (int(speech[-1]) + 1) * FRAME + pad)
    return a, b


def select(n: int) -> list[int]:
    if n <= MAX_ITEMS:
        return list(range(n))
    return sorted({round(k * (n - 1) / (MAX_ITEMS - 1)) for k in range(MAX_ITEMS)})


def build(lang: str, audio_dir: Path | None, show: int = 15) -> dict:
    import numpy as np

    full = LANGS[lang]
    spk_meta = json.loads((base() / "raw" / "speakers.json").read_text())
    index = json.loads((base() / "raw" / "audio_index.json").read_text())
    drops, spk_drops, eligible_n = Counter(), Counter(), {}
    recs, examples = [], []
    out_dir = base() / "items" / lang
    for rec in index:
        if rec["language"] != full:
            continue
        sid = rec["speaker_id"]
        meta = spk_meta.get(sid)
        if meta is None:
            spk_drops["not in the spreadsheet"] += 1
            continue
        if meta["nativeness_ave"] is None:
            spk_drops["no nativeness rating"] += 1
            continue
        if meta["language"] != full:
            spk_drops["spreadsheet language differs from the recording"] += 1
            continue
        if any(BAD_NOTE in n for n in rec["notes"]):
            spk_drops["bullet / duration mismatch (audio_index note)"] += 1
            continue
        lines = parse_sub((base() / "raw" / rec["transcript"]).read_text(encoding="utf-8"))
        cands = []
        for k, (raw, s, e) in enumerate(lines):
            if s is None:
                drops["no time bullet"] += 1
                continue
            clean, why = clean_line(raw, lang)
            if clean is None:
                drops[why] += 1
                continue
            if len(clean.split()) < MIN_WORDS:
                drops["fewer than 3 words"] += 1
                continue
            examples.append((raw, clean))
            cands.append((k, raw, clean, s, e))
        x = None
        if audio_dir is not None and cands:
            import soundfile as sf

            from pronunciada.audio import resample

            wav = audio_dir / Path(rec["path"]).name
            if not wav.exists():
                spk_drops["audio file missing"] += 1
                continue
            y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
            x = resample(y.mean(axis=1), int(sr), SR)
            if max(e for *_, e in cands) > len(x) / SR * 1000 + 1000:
                spk_drops["last bullet more than 1 s after the end of the audio"] += 1
                continue
        good = []
        for k, raw, clean, s, e in cands:
            if x is not None:
                a, b = trim_span(x, int(s * SR / 1000), min(len(x), int(e * SR / 1000)))
                dur = (b - a) / SR
            else:
                a, b, dur = None, None, (e - s) / 1000
            if dur < MIN_S:
                drops["too short"] += 1
                continue
            if dur > MAX_S:
                drops["too long"] += 1
                continue
            good.append((k, raw, clean, s, e, a, b, dur))
        eligible_n[sid] = len(good)
        if len(good) < MIN_ITEMS:
            spk_drops["fewer than 3 eligible items"] += 1
            continue
        for j in select(len(good)):
            k, raw, clean, s, e, a, b, dur = good[j]
            rid = f"l3hk-{lang}-{sid.replace('.', '-')}-{k}"
            dst = out_dir / f"{rid}.flac"
            lab = {"corpus": f"l3hk-{lang}", "native": False, "rating": meta["nativeness_ave"],
                   "level": meta["level"], "native_teacher": meta["nativeT"], "immersion": meta["immersion"],
                   "start_ms": s, "end_ms": e, "raw_text": raw, "source_file": rec["transcript"],
                   "source_audio": Path(rec["path"]).name}
            if x is not None:
                from bench.data.common import write_flac

                z, L, g, capped, silent = normalise(np.ascontiguousarray(x[a:b]))
                lab.update(start_ms=round(a / SR * 1000), end_ms=round(b / SR * 1000), bullet_start_ms=s,
                           bullet_end_ms=e, level_dbfs_before=round(L, 2), gain_db=round(g, 2),
                           peak_capped=capped, silent=silent)
                dur = write_flac(dst, z, SR)
            recs.append(make_record(rid, dst, lang, clean, "test", f"l3hk-{sid}", dur, lab))
    n = write_jsonl(base() / f"test_{lang}.jsonl", recs)
    ev = sorted(eligible_n.values())
    summary = {"lang": lang, "audio": audio_dir is not None, "items": n,
               "speakers": len({r["speaker"] for r in recs}),
               "speakers_reaching_selection": len(eligible_n),
               "eligible_per_speaker": {"median": float(np.median(ev)) if ev else None,
                                        "p10": float(np.percentile(ev, 10)) if ev else None},
               "utterance_drops": dict(drops.most_common()), "speaker_drops": dict(spk_drops.most_common()),
               "eligible_by_speaker": eligible_n, "licence": LICENCE}
    (base() / f"build_{lang}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    import random

    summary["examples"] = random.Random(15).sample(examples, min(show, len(examples)))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("speakers")
    b = sub.add_parser("build")
    b.add_argument("--lang", choices=sorted(LANGS), required=True)
    b.add_argument("--audio", type=Path)
    b.add_argument("--no-audio", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "speakers":
        s = speakers_json()
        print(f"{len(s)} speakers -> {base() / 'raw' / 'speakers.json'}")
        return 0
    if not a.no_audio and a.audio is None:
        ap.error("--audio DIR is required unless --no-audio")
    s = build(a.lang, None if a.no_audio else a.audio)
    for raw, clean in s.pop("examples"):
        print(f"- {raw}\n  -> {clean}")
    s.pop("eligible_by_speaker")
    print(json.dumps(s, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
