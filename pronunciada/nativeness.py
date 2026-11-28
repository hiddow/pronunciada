"""How native a recording sounds, from the speech model's pooled activations (numpy only).

A linear model over the utterance-pooled activations (mean ++ std over the speech frames) of four
encoder stacks, trained to separate Common Voice speakers who declare a native accent from speakers
who declare a non-native one (German, French and English; bench/calib/train_nativeness.py). Its raw
score is put on a per-language scale with native reference recordings: u = (score - median) / spread
of that language's FLEURS-train speakers, so u is about 0 for a native speaker and clearly negative
for a non-native one.

The scorer uses it for one thing: in the languages listed in config "nativeness", the 0-10 sentence
total loses up to `max` points as u falls from `start` to `start - width`. Above `start` nothing
changes, so native speakers keep their score. It does not rank learners among themselves; every
probability, the word and sound scores and the other sentence scores do not read it.
PRONUNCIADA_NATIVENESS=0 turns it off.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


class Nativeness:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.mu, self.sd = z["mu"].astype(np.float64), z["sd"].astype(np.float64)
            self.W, self.b = z["W"].astype(np.float64), float(z["b"][0])
            self.meta = json.loads(bytes(z["meta"]).decode("utf-8"))
        self.layers = tuple(self.meta["layers"])
        self.ref = {k: (float(a), float(s)) for k, (a, s) in self.meta["reference"].items()}

    def u(self, pooled: dict | None, lang: str) -> float | None:
        """The score in the language's reference units, or None when the activations or the
        language's reference are missing."""
        if not pooled or lang not in self.ref or any(k not in pooled for k in self.layers):
            return None
        v = np.concatenate([np.asarray(pooled[k], np.float64) for k in self.layers])
        m, s = self.ref[lang]
        return float(((((v - self.mu) / self.sd) @ self.W + self.b) - m) / s)


def penalty(u: float, start: float, width: float, max_points: float) -> float:
    """Points taken off the sentence total: 0 at u >= start, max_points at u <= start - width."""
    return float(max_points * np.clip((start - u) / width, 0.0, 1.0))


def load(name: str | None, calib_dir=None) -> Nativeness | None:
    if not name or os.environ.get("PRONUNCIADA_NATIVENESS", "1") == "0":
        return None
    from . import calibrate as C

    p = (Path(calib_dir) if calib_dir else C.data_dir()) / f"{name}.npz"
    return Nativeness(p) if p.exists() else None
