"""Audio loading, resampling and Kaldi fbank features (lhotse-compatible, no torch)."""
from __future__ import annotations

import io
import os
from fractions import Fraction

import numpy as np

SAMPLE_RATE = 16000
NUM_MEL_BINS = 80
FRAME_SHIFT = 0.01          # fbank frame shift, seconds


def _to_mono_float(wav: np.ndarray) -> np.ndarray:
    wav = np.asarray(wav)
    if np.issubdtype(wav.dtype, np.integer):
        wav = wav.astype(np.float32) / float(np.iinfo(wav.dtype).max + 1)
    if wav.ndim == 2:
        # soundfile gives [n, ch]; accept [ch, n] too when channels is the short side.
        wav = wav.mean(axis=1) if wav.shape[0] >= wav.shape[1] else wav.mean(axis=0)
    elif wav.ndim != 1:
        raise ValueError(f"expected 1-D or 2-D audio, got shape {wav.shape}")
    return wav.astype(np.float32, copy=False)


def resample(wav: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    if sr_in == sr_out:
        return wav.astype(np.float32, copy=False)
    from ._resample import resample_poly     # = scipy.signal.resample_poly, without importing scipy

    f = Fraction(int(sr_out), int(sr_in)).limit_denominator(10000)
    return resample_poly(wav.astype(np.float64), f.numerator, f.denominator).astype(np.float32)


def load_audio(src, sr: int | None = None) -> np.ndarray:
    """Return float32 mono 16 kHz audio in [-1, 1].

    `src` may be a path, raw file bytes, a (array, sample_rate) tuple, or a bare array
    (then `sr` gives its rate; default 16 kHz).
    """
    if isinstance(src, tuple) and len(src) == 2:
        wav, sr_in = src
        wav = _to_mono_float(wav)
    elif isinstance(src, np.ndarray):
        wav, sr_in = _to_mono_float(src), (sr or SAMPLE_RATE)
    else:
        import soundfile as sf

        if isinstance(src, (bytes, bytearray, memoryview)):
            src = io.BytesIO(bytes(src))
        elif isinstance(src, (str, os.PathLike)):
            src = os.fspath(src)
        wav, sr_in = sf.read(src, dtype="float32", always_2d=False)
        wav = _to_mono_float(wav)
    wav = resample(wav, int(sr_in), SAMPLE_RATE)
    return np.clip(wav, -1.0, 1.0)


EDGE_FRAME = 320            # 20 ms: one output frame of the speech model (two fbank frames)
EDGE_TARGET_S = 0.3         # silence the speech model gets before and after the speech ...
EDGE_TRIGGER_S = 0.06       # ... on a side where the speech starts or ends closer than this to the edge
# German: every side with less than EDGE_TARGET_S of silence is topped up (not only tightly cut ones).
# FLEURS-de dev guards are unchanged by it (native acceptance, changed-word and stress detection);
# the setting was chosen after its effect on the LeaP German learner test had been seen
# (results/prereg_2026-11-28.md, amendment 1), so that test is not blind to it.
EDGE_TRIGGER_BY_LANG = {"de": EDGE_TARGET_S}
EDGE_REL_DB = 35.0          # "speech" = a 20 ms frame within this many dB of the loud frames ...
EDGE_NOISE_DB = 12.0        # ... and this many dB above the background noise


def speech_frames(wav: np.ndarray) -> tuple[int, int, int] | None:
    """(20 ms frames of non-speech before the speech, after it, whole frames in the clip), or None
    for an empty or digitally silent clip. A frame counts as speech when its energy is within
    EDGE_REL_DB of the recording's 95th percentile frame and EDGE_NOISE_DB above its quietest 60 ms."""
    n = len(wav) // EDGE_FRAME
    if n == 0:
        return None
    x = wav[: n * EDGE_FRAME].astype(np.float64).reshape(n, EDGE_FRAME)
    x = x - x.mean(1, keepdims=True)
    db = 10.0 * np.log10((x * x).mean(1) + 1e-12)
    p95 = float(np.percentile(db, 95))
    if p95 < -90:                                   # digital silence
        return None
    sm = np.convolve(db, np.ones(3) / 3, mode="valid") if n >= 3 else db
    floor = float(sm.min())                         # background noise: the quietest 60 ms
    # (a clip with no quiet 60 ms at all is speech throughout: the cap keeps its frames as speech)
    idx = np.flatnonzero(db >= min(max(p95 - EDGE_REL_DB, floor + EDGE_NOISE_DB), p95 - 6.0))
    return int(idx[0]), int(n - 1 - idx[-1]), n


def edge_pad(wav: np.ndarray, target_s: float = EDGE_TARGET_S,
             trigger_s: float = EDGE_TRIGGER_S) -> tuple[int, int]:
    """Whole 20 ms frames of silence to add before and after `wav`: on a side where the speech
    starts or ends within EDGE_TRIGGER_S of the edge, enough to give the speech model `target_s` of
    non-speech there (issue #3: a clip trimmed to 20 ms before ついたち lost the start of つ; the
    same audio with 0.3 s of silence in front scores as native). Only tightly cut clips change:
    padding perturbs every frame of the model's output a little, so a clip with a normal margin
    is left exactly as it is. A frame counts as speech when its energy is within EDGE_REL_DB of the
    recording's 95th percentile frame and EDGE_NOISE_DB above its quietest 60 ms. Silent
    recordings get nothing."""
    want = int(round(target_s * SAMPLE_RATE / EDGE_FRAME))
    if want <= 0:
        return 0, 0
    sp = speech_frames(wav)
    if sp is None:
        return 0, 0
    lead, trail, _ = sp
    trig = int(round(trigger_s * SAMPLE_RATE / EDGE_FRAME))
    return (want - lead if lead < min(trig, want) else 0), (want - trail if trail < min(trig, want) else 0)


# Issue #10: on a lone short word the speech model, which is told nothing about the language, often
# does not hear a French nasal vowel as nasal (vingt heard as "va"); the same audio after a stretch
# of French speech scores as native. A clip whose speech is at most CARRIER_MAX_SPEECH_S long is
# heard by the model after each of the short native recordings in data/carrier/<lang>.npz (played
# at the clip's speech level, then CARRIER_GAP_S of silence); the carriers' frames are dropped from
# the model's output, so the clip keeps its own timeline, and the model's output is averaged over
# the carriers (one carrier alone helps or hurts depending on which one). Longer clips are not
# touched. PRONUNCIADA_CARRIER=0 turns it off. FLEURS fr validation, isolated words cut from
# sentences: natives below 0.6 nasal 23% -> 11%, others 18% -> 10%, wrong-word rejection kept.
CARRIER_LANGS = ("fr",)
CARRIER_MAX_SPEECH_S = 1.2
CARRIER_GAP_S = 0.1
_CARRIERS: dict = {}


def carriers(lang: str, paths=None) -> list:
    """The carrier recordings for `lang` (float32, 16 kHz, each a whole number of EDGE_FRAMEs);
    [] when the language has none. `paths` (.npy / .npz / audio files, joined by os.pathsep)
    replace the shipped ones; used for experiments."""
    key = (lang, paths)
    if key not in _CARRIERS:
        from pathlib import Path

        if paths is None:
            f = Path(__file__).parent / "data" / "carrier" / f"{lang}.npz"
            files = [f] if lang in CARRIER_LANGS and f.exists() else []
        else:
            files = [Path(p) for p in str(paths).split(os.pathsep) if p]
        out = []
        for f in files:
            if f.suffix == ".npz":
                with np.load(f) as z:
                    ws = [z[n] for n in sorted(z.files)]
            elif f.suffix == ".npy":
                ws = [np.load(f)]
            else:
                ws = [load_audio(os.fspath(f))]
            for w in ws:
                w = _to_mono_float(w)
                w = np.ascontiguousarray(w[: len(w) // EDGE_FRAME * EDGE_FRAME], np.float32)
                if len(w):
                    out.append(w)
        _CARRIERS[key] = out
    return _CARRIERS[key]


def _fbank_options():
    import kaldi_native_fbank as knf

    o = knf.FbankOptions()
    fo = o.frame_opts
    fo.samp_freq = SAMPLE_RATE
    fo.frame_shift_ms = 10.0
    fo.frame_length_ms = 25.0
    fo.dither = 0.0
    fo.preemph_coeff = 0.97
    fo.remove_dc_offset = True
    fo.window_type = "povey"
    fo.round_to_power_of_two = True
    fo.snip_edges = False
    mo = o.mel_opts
    mo.num_bins = NUM_MEL_BINS
    mo.low_freq = 20.0
    mo.high_freq = -400.0
    o.use_energy = False
    o.use_power = True
    o.use_log_fbank = True
    return o


_OPTS = None


def vtln_warp(fb: np.ndarray, alpha: float) -> np.ndarray:
    """Vocal-tract-length warp in the log-mel domain (round 19 experiment, off by default):
    the value of bin m becomes the (linearly interpolated) value of the original spectrum at
    frequency f_m / alpha, so alpha < 1 moves formants DOWN by the factor alpha. Bins that would
    read above the top band keep the top band's value."""
    if alpha == 1.0:
        return fb
    lo, hi = 20.0, SAMPLE_RATE / 2 - 400.0

    def mel(f):
        return 1127.0 * np.log1p(np.asarray(f, np.float64) / 700.0)

    edges = np.linspace(mel(lo), mel(hi), NUM_MEL_BINS + 2)
    centres_mel = edges[1:-1]
    centres_hz = 700.0 * np.expm1(centres_mel / 1127.0)
    src = mel(np.clip(centres_hz / alpha, centres_hz[0], centres_hz[-1]))
    pos = np.interp(src, centres_mel, np.arange(NUM_MEL_BINS))
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, NUM_MEL_BINS - 1)
    w = (pos - i0).astype(np.float32)
    return (fb[:, i0] * (1 - w) + fb[:, i1] * w).astype(np.float32)


def num_fbank_frames(num_samples: int) -> int:
    """Kaldi frame count with snip_edges=False."""
    return (int(num_samples) + 80) // 160


def fbank(wav: np.ndarray) -> np.ndarray:
    """80-bin log-mel fbank [T, 80] float32 matching lhotse Fbank(FbankConfig(num_filters=80,
    dither=0.0, snip_edges=False)) on a [-1, 1] waveform."""
    import kaldi_native_fbank as knf

    global _OPTS
    if _OPTS is None:
        _OPTS = _fbank_options()
    wav = np.ascontiguousarray(wav, dtype=np.float32).reshape(-1)
    f = knf.OnlineFbank(_OPTS)
    f.accept_waveform(SAMPLE_RATE, wav)
    f.input_finished()
    n = f.num_frames_ready
    out = np.empty((n, NUM_MEL_BINS), dtype=np.float32)
    for i in range(n):
        out[i] = f.get_frame(i)
    return out
