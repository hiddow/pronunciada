"""SPLLOC2 picture-story audio (SLABank / TalkBank, doi:10.21415/T5RG7C): fetch with your own TalkBank login.

    python bench/learners/splloc_fetch.py

TalkBank data is password protected and CC BY-NC-SA 4.0: evaluation only, never redistributed, never
sent to a cloud service. This script asks for your TalkBank e-mail and password in the terminal,
signs in at TalkBank's own login endpoint over HTTPS, and keeps the session cookie in memory only
(nothing is written to disk or printed). It then downloads the recordings of the two picture
stories (Cat, Hermanas: 60 learners + 15 native speakers, 150 files, about 6 GB) one at a time,
converts each to 16 kHz mono FLAC and deletes the original, so little disk is needed. Resumable.

The file list comes from the transcripts (SPLLOC2.zip from the corpus page, unpacked to
$PRONUNCIADA_CACHE/data/learners-splloc/raw/SPLLOC2). Native recordings are MP3 (128 kb/s, 44.1 kHz,
stereo), learner recordings WAV: every learner file also gets an "mp3eq" copy that went through the
same MP3 encoding, so a native-vs-learner test cannot be won by telling the formats apart.
Needs ffmpeg and ffprobe. Standard library only.
"""
from __future__ import annotations

import getpass
import http.cookiejar
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

AUTH = "https://sla2.talkbank.org"
MEDIA = "https://media.talkbank.org/slabank/Spanish/SPLLOC2"
CACHE = Path(os.environ.get("PRONUNCIADA_CACHE") or Path.home() / ".cache" / "pronunciada")
ROOT = CACHE / "data" / "learners-splloc"
TASKS = ("Cat", "Hermanas")
GROUPS = ("Native", "10", "13", "UG")


def wanted() -> list[tuple[str, str, str]]:
    """(task, group, media file name) for every transcript of the two picture stories."""
    out = []
    for task in TASKS:
        for grp in GROUPS:
            for p in sorted((ROOT / "raw" / "SPLLOC2" / task / grp).glob("*.cha")):
                out.append((task, grp, p.stem + (".mp3" if grp == "Native" else ".wav")))
    return out


def post(opener, route: str, payload: dict) -> dict:
    req = urllib.request.Request(f"{AUTH}/{route}", data=json.dumps(payload).encode(),
                                 headers={"Content-type": "application/json", "Origin": "https://talkbank.org"})
    with opener.open(req, timeout=60) as r:
        return json.loads(r.read().decode() or "{}")


def run(*a) -> None:
    subprocess.run(a, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def convert(src: Path, dst_dir: Path, stem: str, is_wav: bool) -> dict:
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(src)],
                                     capture_output=True, text=True, check=True).stdout)["streams"][0]
    run("ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst_dir / f"{stem}.flac"))
    meta = {"file": src.name, "bytes": src.stat().st_size, "codec": info.get("codec_name"), "sr": info.get("sample_rate"),
            "channels": info.get("channels"), "bit_rate": info.get("bit_rate"), "seconds": float(info.get("duration") or 0)}
    if is_wav:
        tmp = src.with_suffix(".eq.mp3")
        run("ffmpeg", "-y", "-i", str(src), "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "128k", str(tmp))
        run("ffmpeg", "-y", "-i", str(tmp), "-ac", "1", "-ar", "16000", str(dst_dir / f"{stem}.mp3eq.flac"))
        tmp.unlink()
        meta["mp3eq"] = "libmp3lame 128k 44100 stereo"
    return meta


def main() -> int:
    files = wanted()
    if len(files) != 150:
        print(f"expected 150 transcripts under {ROOT / 'raw' / 'SPLLOC2'}, found {len(files)}: unpack SPLLOC2.zip there first")
        return 1
    todo = [(t, g, f) for t, g, f in files if not (ROOT / "audio" / "SPLLOC2" / t / g / (Path(f).stem + ".json")).exists()]
    print(f"{len(files) - len(todo)} of 150 recordings already here, {len(todo)} to fetch")
    if not todo:
        return 0
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    email = input("TalkBank e-mail: ").strip()
    r = post(opener, "logInUser", {"email": email, "pswd": getpass.getpass("TalkBank password (not shown): ")})
    if not post(opener, "isLoggedIn", {}).get("success", False) and not r.get("success", False):
        print("TalkBank did not accept the login:", str(r.get("respMsg", r))[:200])
        return 1
    print("signed in; downloading (safe to leave running, Ctrl-C and rerun to resume)", flush=True)
    t0, done = time.time(), 0
    with tempfile.TemporaryDirectory(dir=str(ROOT)) as td:
        for k, (task, grp, fn) in enumerate(todo):
            dst = ROOT / "audio" / "SPLLOC2" / task / grp
            dst.mkdir(parents=True, exist_ok=True)
            src = Path(td) / fn
            try:
                with opener.open(f"{MEDIA}/{task}/{grp}/{fn}?f=save", timeout=600) as resp, open(src, "wb") as f:
                    head = resp.read(16)
                    if head[:1] == b"<":                      # an HTML page instead of audio: not authorised
                        print(f"  {task}/{grp}/{fn}: got a web page, not audio (login expired or no access); stopping")
                        return 1
                    f.write(head)
                    while chunk := resp.read(1 << 20):
                        f.write(chunk)
                meta = convert(src, dst, Path(fn).stem, fn.endswith(".wav"))
                (dst / (Path(fn).stem + ".json")).write_text(json.dumps(meta))
                done += 1
            except Exception as e:  # noqa: BLE001  (keep going; a rerun retries the file)
                print(f"  {task}/{grp}/{fn}: {type(e).__name__}: {str(e)[:120]}", flush=True)
            finally:
                src.unlink(missing_ok=True)
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                print(f"  {k + 1}/{len(todo)}  {(time.time() - t0) / 60:.0f} min", flush=True)
    try:
        post(opener, "logOutUser", {})
    except Exception:  # noqa: BLE001
        pass
    print(f"done: {done} fetched, {len(todo) - done} failed (rerun to retry)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
