"""Shared helpers of the sound-feedback bench: margins from a dumped candidate table."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from pronunciada import articulatory as A

CLIP = 40.0


def expected_side(o: dict, i: int, against: str | None = None) -> float:
    """pronunciada.contrast.Table.expected_side on a dumped row."""
    names, L = o["names"][i], o["L"][i].astype(np.float64)
    v = [L[0]] if names[0] != against else []
    for k in range(o["n_alt"][i]):
        if names[1 + k] != against:
            v.append(L[1 + k] + o["alt_w"][i][k])
    return float(np.logaddexp.reduce(v)) if v else -np.inf


@lru_cache(maxsize=None)
def ndiff(a: str, b: str) -> int:
    try:
        d = A.diff(a, b)
    except KeyError:
        return 99
    return 99 if "type" in d else len(d)


def pair_samples(o: dict, near: int = 2):
    """Planted two-way samples from one native row. Yields (expected, against, margin, label):
    label 1 = the native sound X with a competitor C (X was said); label 0 = the same position
    with the reference demanding C (alternatives cleared) against X (so C was not said)."""
    for i, names in enumerate(o["names"]):
        if not names:
            continue
        x = names[0]
        L = o["L"][i].astype(np.float64)
        alts = set(names[1:1 + o["n_alt"][i]])
        for k in range(1 + o["n_alt"][i], len(names)):
            c = names[k]
            if ndiff(x, c) > near:
                continue
            yield x, c, expected_side(o, i, c) - L[k], 1, i
            if c not in alts:
                yield c, x, L[k] - L[0], 0, i


def open_margin(o: dict, i: int, expected_k: int = 0):
    """(best competitor, margin) of the open (unnamed) contrast at sound i. expected_k > 0 plants
    names[k] as the expected sound (alternatives cleared)."""
    names, L = o["names"][i], o["L"][i].astype(np.float64)
    if expected_k == 0:
        skip = set(names[:1 + o["n_alt"][i]])
        idx = [k for k in range(len(names)) if names[k] not in skip]
        if not idx:
            return None, np.nan
        k = max(idx, key=lambda q: L[q])
        return names[k], expected_side(o, i, names[k]) - L[k]
    idx = [k for k in range(len(names)) if k != expected_k]
    k = max(idx, key=lambda q: L[q])
    return names[k], L[expected_k] - L[k]


def logistic_fit(m, y, w=None, fit_bias: bool = True):
    """(slope, bias) of P(y = 1) = sigmoid(slope * clip(m) + bias), classes weighted equally."""
    from sklearn.linear_model import LogisticRegression

    m = np.clip(np.asarray(m, np.float64), -CLIP, CLIP)
    y = np.asarray(y, int)
    if w is None:
        w = np.where(y == 1, 0.5 / max((y == 1).sum(), 1), 0.5 / max((y == 0).sum(), 1)) * len(y)
    lr = LogisticRegression(C=1e6, fit_intercept=fit_bias, max_iter=1000).fit(m[:, None], y, sample_weight=w)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0]) if fit_bias else 0.0


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
