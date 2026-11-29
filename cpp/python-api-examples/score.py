#!/usr/bin/env python3
"""Score a recording with the Pronunciada C API, through ctypes (no Python package needed).

    python score.py --lib build/pronunciada/c-api/libpronunciada-c-api.dylib \
        --model model.q4.onnx --bundle pronunciada-en.bin --wav clip.wav --target target.json

Build the shared library with -DBUILD_SHARED_LIBS=ON. The WAV file must be 16 kHz mono 16-bit PCM.
"""
import argparse
import array
import ctypes
import wave
from ctypes import POINTER, c_char_p, c_float, c_int32, c_uint64, c_void_p


class Config(ctypes.Structure):
    _fields_ = [("model", c_char_p), ("bundle", c_char_p), ("num_threads", c_int32), ("provider", c_char_p),
                ("debug", c_int32)]


class Sound(ctypes.Structure):
    _fields_ = [("ipa", c_char_p), ("prob", c_float), ("prob_lenient", c_float), ("prob_strict", c_float),
                ("start", c_float), ("end", c_float), ("heard", c_char_p), ("contrast", c_float)]


class Syllable(ctypes.Structure):
    _fields_ = [("text", c_char_p), ("first_sound", c_int32), ("num_sounds", c_int32), ("start", c_float),
                ("end", c_float), ("tone_expected", c_int32), ("tone_heard", c_int32), ("tone_prob", c_float),
                ("prob", c_float), ("stress_expected", c_int32), ("stress_prob", c_float)]


class Word(ctypes.Structure):
    _fields_ = [("text", c_char_p), ("prob", c_float), ("sounds_prob", c_float), ("present_prob", c_float),
                ("tone_prob", c_float), ("omitted", c_int32), ("start", c_float), ("end", c_float),
                ("first_sound", c_int32), ("num_sounds", c_int32), ("first_syllable", c_int32),
                ("num_syllables", c_int32), ("stress_prob", c_float)]


class Result(ctypes.Structure):
    _fields_ = [("error", c_char_p), ("prob", c_float), ("strictness", c_float), ("completeness", c_float),
                ("num_words", c_int32), ("num_syllables", c_int32), ("num_sounds", c_int32),
                ("words", POINTER(Word)), ("syllables", POINTER(Syllable)), ("sounds", POINTER(Sound)),
                ("warnings", c_char_p), ("json", c_char_p)]


def load(path: str):
    lib = ctypes.CDLL(path)
    lib.PronunciadaCreateScorer.restype = c_void_p
    lib.PronunciadaCreateScorer.argtypes = [POINTER(Config)]
    lib.PronunciadaDestroyScorer.argtypes = [c_void_p]
    lib.PronunciadaScore.restype = POINTER(Result)
    lib.PronunciadaScore.argtypes = [c_void_p, POINTER(c_float), c_int32, c_int32, c_char_p, c_float]
    lib.PronunciadaDestroyResult.argtypes = [POINTER(Result)]
    return lib


def read_wave(path: str):
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit("the example reads 16-bit mono WAV files")
        pcm = array.array("h", w.readframes(w.getnframes()))
        return [s / 32768.0 for s in pcm], w.getframerate()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--strictness", type=float, default=0.5)
    a = ap.parse_args()

    lib = load(a.lib)
    config = Config(a.model.encode(), a.bundle.encode(), 0, b"cpu", 0)
    scorer = lib.PronunciadaCreateScorer(ctypes.byref(config))
    if not scorer:
        raise SystemExit("could not create the scorer")
    samples, rate = read_wave(a.wav)
    buf = (c_float * len(samples))(*samples)
    with open(a.target, "rb") as f:
        target = f.read()
    res = lib.PronunciadaScore(scorer, buf, len(samples), rate, target, a.strictness)
    r = res.contents
    if r.error:
        raise SystemExit(r.error.decode())
    print(f"sentence {r.prob:.3f}   completeness {r.completeness:.2f}")
    for i in range(r.num_words):
        w = r.words[i]
        sounds = " ".join(f"{r.sounds[j].ipa.decode()}:{r.sounds[j].prob:.2f}"
                          for j in range(w.first_sound, w.first_sound + w.num_sounds))
        print(f"  {w.text.decode():<14} {w.prob:.3f}  {w.start:6.2f}-{w.end:5.2f} s   {sounds}")
    lib.PronunciadaDestroyResult(res)
    lib.PronunciadaDestroyScorer(scorer)


if __name__ == "__main__":
    main()
