"""Extra sounds: something was said between two expected sounds that the text does not have.

MEASURED AND LEFT OUT OF THE PACKAGE (1.1.6): on real learner speech only 22 % of the annotated
added sounds were found (results/sound_feedback_2026-12.md, part 4). This module stays under
bench/ so that the measurement can be reproduced; nothing in pronunciada imports it.

    extra_sounds(result) -> [{"kind": "extra", "after": {"word_index", "phone_index"} | None,
                              "before": {...} | None, "word_index", "time", "heard",
                              "confidence", "margin"}]

For every gap between two neighbouring expected sounds (and before the first / after the last)
the reference lattice is re-scored with one more sound inserted there, for every sound of the
language (pronunciada.contrast.chain_scores, the full sum over alignments). margin = the best
inserted sound's log-likelihood minus the unchanged reference's; confidence is a logistic of it
(results/tables/sound_feedback_extra_bars.json, fitted on planted cases by
bench/sound_feedback/extra_fit.py). An item is returned when confidence >= the fitted bar.
"""
from __future__ import annotations

import numpy as np

import json
from functools import lru_cache
from pathlib import Path

from pronunciada import contrast as C
from pronunciada.lattice import slots_from_reference
from pronunciada.text.ipa import to_ids

FRAME = 0.02
T0 = 0.03
BARS = Path(__file__).resolve().parents[2] / "results" / "tables" / "sound_feedback_extra_bars.json"


@lru_cache(maxsize=1)
def bars() -> dict:
    """Per-language slope / bias / bar of the extra-sound confidence ({} when not fitted)."""
    try:
        return json.loads(BARS.read_text(encoding="utf-8")).get("langs", {})
    except (FileNotFoundError, OSError):
        return {}


def slot_gap_margins(lpa: np.ndarray, slots: list, lang: str, gaps=None) -> tuple[list[int], np.ndarray, list]:
    """(gaps, margin per gap, best inserted sound per gap) for a slot list: the log-likelihood
    with the best single sound of the language inserted after slot g (g = -1: before the first)
    minus the log-likelihood of the slot list itself."""
    from pronunciada.align import emission_table, forward_log
    from pronunciada.lattice import build_lattice

    n = len(slots)
    gaps = list(range(-1, n)) if gaps is None else list(gaps)
    names = list(C.candidates(lang, True)) + list(C.candidates(lang, False))
    if not names or not gaps or not np.ndim(lpa) == 2 or not len(lpa):
        return gaps, np.full(len(gaps), -np.inf), [None] * len(gaps)
    L_can = float(forward_log(build_lattice(slots), emission_table(lpa))[0])
    q = [(("ins", g), tuple(to_ids(c))) for g in gaps for c in names]
    L = C.chain_scores(lpa, slots, q).reshape(len(gaps), len(names))
    k = L.argmax(1)
    return gaps, L[np.arange(len(k)), k] - L_can, [names[j] for j in k]


def gap_margins(lpa: np.ndarray, ref, gaps=None) -> tuple[list[int], np.ndarray, list]:
    return slot_gap_margins(lpa, slots_from_reference(ref), ref.lang, gaps)


def confidence(margin: float, P: dict) -> float:
    z = P["slope"] * float(min(max(margin, -C.MARGIN_CLIP), C.MARGIN_CLIP)) + P["bias"]
    return float(1.0 / (1.0 + np.exp(-min(max(z, -60.0), 60.0))))


def extra_sounds(result, omitted=(), min_confidence: float | None = None) -> list[dict]:
    """Extra-sound items of a SentenceResult, most confident first. [] when the calibration is
    not shipped or nothing clears the bar."""
    c = getattr(result, "_pronunciada", None)
    if c is None or c.get("lpa") is None:
        return []
    ref, ev, lpa = c["ref"], c["ev"], c["lpa"]
    P = bars().get(ref.lang)
    if not P:
        return []
    if not np.isfinite(ev.L_can) or ev.L_can <= -1e5 or not len(ref.phones):
        return []
    key = "extra_gap_margins"
    if c.get(key) is None:
        c[key] = gap_margins(lpa, ref)
    gaps, m, best = c[key]
    bar = P["bar"] if min_confidence is None else min_confidence
    n = len(ref.phones)
    out = []
    for g, mm, nm in zip(gaps, m, best):
        conf = confidence(mm, P) if np.isfinite(mm) else 0.0
        if conf < bar or nm is None:
            continue
        a, b = (g if g >= 0 else None), (g + 1 if g + 1 < n else None)
        wa = ref.phones[a].word if a is not None else None
        wb = ref.phones[b].word if b is not None else None
        if (wa in omitted or wa is None) and (wb in omitted or wb is None):
            continue
        sa = ev.slots[a].end_frame if a is not None else 0
        sb = ev.slots[b].start_frame if b is not None else ev.n_frames
        loc = lambda i: None if i is None else {"word_index": int(ref.phones[i].word),  # noqa: E731
                                                "phone_index": int(i - ref.words[ref.phones[i].word].phones[0])}
        inside = wa is not None and wa == wb
        out.append({"kind": "extra", "after": loc(a), "before": loc(b),
                    "word_index": int(wa) if inside else None, "within_word": bool(inside),
                    "time": round(float((sa + sb) / 2 * FRAME + T0), 3), "heard": nm,
                    "confidence": round(conf, 3), "margin": round(float(mm), 3)})
    out.sort(key=lambda d: -d["confidence"])
    return out


__all__ = ["extra_sounds", "gap_margins", "slot_gap_margins", "confidence", "bars"]
