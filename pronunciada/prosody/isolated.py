"""Tone of a one-syllable Mandarin prompt (issue 12: flashcard drills).

The sequence tone model was trained on connected speech. On a syllable said on its own it misses the
speaker's pitch register and has rarely heard a full citation contour (tone 3 as 2-1-4), so it
flagged most native isolated syllables. For one-syllable prompts a small gradient-boosted tree
model (tone_zh_isolated.npz, numpy only) reads
  * the sequence model's tone probabilities at the five register offsets of ISOLATED_OFFSETS, and
  * the shape of the pitch contour over the voiced stretch around the aligned syllable,
and gives probabilities for tones 1-4. Trained on the last syllable of AISHELL-3 train sentences
cut out of their sentence and on Common Voice zh-CN one-character recordings (one half of the
speakers); tested on the other speakers (results/issue12_single_syllable_tone.md).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

STEM = "tone_zh_isolated"
CTX_BEFORE, CTX_AFTER = 30, 60      # frames of pitch track kept around the syllable window
N_FEATURES = 25 + 5 + 12 + 5 + 14 + 1


@lru_cache(maxsize=1)
def _model(data_dir: str):
    d = Path(data_dir)
    z = np.load(d / f"{STEM}.npz")
    meta = json.loads((d / f"{STEM}.json").read_text())
    return {k: z[k] for k in z.files}, meta


def available(data_dir) -> bool:
    return (Path(data_dir) / f"{STEM}.npz").exists()


def _runs(v: np.ndarray, gap: int = 3) -> list[tuple[int, int]]:
    idx = np.flatnonzero(v)
    if not len(idx):
        return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > gap + 1:
            out.append((s, p + 1))
            s = i
        p = i
    out.append((s, p + 1))
    return out


def _median_filter(x: np.ndarray, k: int) -> np.ndarray:
    pad = np.pad(x, k // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)


def _contour(f0, voiced, voicing, ws, we):
    """Semitone contour (octave jumps repaired, median-smoothed) over the voiced runs that overlap
    the syllable window [ws, we) (+-5 frames), unvoiced frames interpolated."""
    v = voiced & (f0 > 0)
    rs = [r for r in _runs(v) if r[1] > ws - 5 and r[0] < we + 5]
    if not rs:
        return None
    a, b = rs[0][0], rs[-1][1]
    vv = v[a:b]
    if vv.sum() < 5:
        return None
    st = 12 * np.log2(np.maximum(f0[a:b], 1.0) / 100.0)
    st = np.interp(np.arange(b - a), np.flatnonzero(vv), st[vv])
    med = _median_filter(st, 15)
    st = np.where(st - med > 9, st - 12, np.where(med - st > 9, st + 12, st))
    st = _median_filter(st, 5)
    return st, vv, voicing[a:b]


def features(P_off: np.ndarray, f0, voiced, voicing, ws: int, we: int) -> np.ndarray:
    """P_off: [5 offsets, 5 tones] sequence-model probabilities; f0 / voiced / voicing: the pitch
    track from CTX_BEFORE frames before the syllable window; [ws, we): the window in that slice."""
    P_off = np.asarray(P_off, np.float32)          # dtypes as in training (float32 track and model)
    P = np.log(np.clip(P_off, 1e-4, 1)).reshape(-1)
    Q = np.log(np.clip(P_off.max(0), 1e-4, 1))
    c = _contour(np.asarray(f0, np.float32), np.asarray(voiced, bool), np.asarray(voicing, np.float32), ws, we)
    if c is None:
        return np.concatenate([P, Q, np.zeros(31), [1.0]])
    st, vv, vp = c
    x = st - st.mean()
    n = len(x)
    pts = np.interp(np.linspace(0, n - 1, 12), np.arange(n), x)
    third = max(2, n // 3)

    def sl(y):
        return np.polyfit(np.arange(len(y)) * 0.01, y, 1)[0] if len(y) >= 2 else 0.0

    im = int(np.argmin(x))
    extra = [x.max() - x.min(), im / n, np.argmax(x) / n, x[:third].mean() - x.min(), x[-third:].mean() - x.min(),
             sl(x[:third]) / 50, sl(x[third:2 * third]) / 50, sl(x[-third:]) / 50, np.log(n), vv.mean(), vp.mean(),
             pts[-1] - pts[0], (x[im:].max() - x[im]) if im < n - 1 else 0.0, (x[:im + 1].max() - x[im])]
    return np.concatenate([P, Q, pts, np.diff(pts)[:5], extra, [0.0]])


def predict(x: np.ndarray, data_dir) -> tuple[np.ndarray, float]:
    """(probabilities of tones 1-4, logit shift of the calibration) for one feature vector."""
    m, meta = _model(str(data_dir))
    node = m["roots"].astype(np.int64).copy()
    leaf = m["leaf"]
    for _ in range(64):
        live = ~leaf[node]
        if not live.any():
            break
        nl = node[live]
        go_left = x[m["feature"][nl]] <= m["threshold"][nl]
        node[live] = np.where(go_left, m["left"][nl], m["right"][nl])
    raw = m["baseline"].copy()
    np.add.at(raw, m["cls"].astype(np.int64), m["value"][node].astype(np.float64))
    raw -= raw.max()
    p = np.exp(raw)
    return p / p.sum(), float(meta["logit_shift"])


def calibrated(p: float, shift: float) -> float:
    """The head's probability of the accepted tone(s), shifted on the logit scale so that wrong
    tones are accepted about as often as by the sequence model on the training clips."""
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) + shift))))
