"""Strict contrast evidence: "was it this sound or that one?" (numpy only). New in 1.1.6.

    c = result.contrast(word_index, phone_index, against="i")   # expected ɪ, did they say i?
    c = result.contrast(word_index, phone_index)                 # the best competitor of the language

Both return a dict:

  expected   the reference sound
  against    the competitor (the named one, or the most likely other sound of the language)
  prob       P(the expected sound was said | the expected one or `against` was said), 0-1
  margin     the raw evidence: log-likelihood of the utterance with the expected sound at this
             position minus the same with `against` there (nats; negative = `against` fits better)
  named      True when the caller named the competitor

Unlike PhoneResult.prob (calibrated to what human raters accept, so a substitution raters
tolerate keeps a high value) this is a two-way acoustic decision. It reads only the evidence
cached on the result (the adapted posteriors and the reference): for every sound the reference
lattice is re-scored with that one position replaced by each candidate sound, everything else
unchanged, with the full CTC sum over alignments (the same quantity as pronunciada.align's
L_can, stitched from one forward / backward pass; `exact=True` builds each lattice explicitly).

The expected side keeps the reference's accepted alternatives of that position (weak forms,
flaps ...) except the competitor itself and "may be dropped"; the competitor side is that one
sound. Nothing here changes any score: PhoneResult.prob, words and sentences do not read it.

`table(result)` returns the whole per-sound candidate table (the "what it sounded like"
evidence of pronunciada.sound_feedback). `chain_scores` also scores a sound inserted between two
positions; the package itself does not use that (extra-sound items were measured and left out,
bench/sound_feedback/extra_sounds.py).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np

from . import articulatory as A
from .align import (_cols, _forward_backward, _lse_cols, _reach_masks, emission_table, forward_log)
from .lattice import BLANK, Slot, build_lattice, concat_lattices, slot_arcs, slots_from_reference
from .text.ipa import to_ids

NEG_INF = -np.inf
MARGIN_CLIP = 40.0          # nats; margins are clipped to +-this before calibration
_BUDGET = 3_000_000         # frames x expanded arcs per batch (memory cap of the stitched pass)


# ----------------------------------------------------------------------------- chain likelihoods

def _variant(slots: list[Slot], pos, ids) -> list[Slot]:
    """The slot list of one query: an int position replaces that slot by the chain; ("ins", g)
    inserts the chain after slot g (g = -1: before the first sound)."""
    one = Slot([(tuple(ids), 0.0, 0)])
    if isinstance(pos, tuple):
        g = pos[1]
        return slots[:g + 1] + [one] + slots[g + 1:]
    return slots[:pos] + [one] + slots[pos + 1:]


def exact_chain_scores(lp: np.ndarray, slots: list[Slot], queries: list[tuple]) -> np.ndarray:
    """Reference implementation: log-likelihood of the lattice with slot i replaced by the single
    token chain `ids` (not skippable), or with the chain inserted after slot g for a query
    (("ins", g), ids); one explicit lattice per query."""
    if not queries:
        return np.zeros(0)
    T = int(lp.shape[0]) if np.ndim(lp) == 2 else 0
    if T == 0:
        return np.full(len(queries), NEG_INF)
    tab = emission_table(lp)
    out = np.empty(len(queries))
    for a in range(0, len(queries), 64):
        part = queries[a:a + 64]
        big, offs = concat_lattices([build_lattice(_variant(slots, pos, ids)) for pos, ids in part])
        out[a:a + len(part)] = forward_log(big, tab, offs)
    return out


def chain_scores(lp: np.ndarray, slots: list[Slot], queries: list[tuple], exact: bool = False) -> np.ndarray:
    """log-likelihood per query (position, token ids): the reference lattice with that slot
    replaced by the one chain, or, for a position ("ins", g), with the chain inserted between
    slot g and slot g + 1 (g = -1 before the first sound, g = n - 1 after the last). Stitched
    from one scaled forward / backward pass on the canonical lattice (states left of the position
    keep their alpha, states right of it their beta); queries whose stitched value is not finite
    are recomputed exactly."""
    R = len(queries)
    T = int(lp.shape[0]) if np.ndim(lp) == 2 else 0
    if R == 0:
        return np.zeros(0)
    if exact or T == 0 or not slots:
        return exact_chain_scores(lp, slots, queries)
    tab = emission_table(lp)
    V = tab.shape[1] - 2
    lat = build_lattice(slots)
    em = np.exp(tab[:, _cols(lat.lab, V)])
    kmax_all = max(len(q[1]) for q in queries)
    slack = 2 * max([len(a[0]) for sl in slots for a in sl.alts] + [1]) + 2 * kmax_all + 2
    m_end, m_start, min_len = _reach_masks(lat, T, slack)
    fb = _forward_backward(lat, em * m_end, em * m_start) if min_len <= T else None
    if fb is None:
        return exact_chain_scores(lp, slots, queries)
    ahat, Asc, bhat, Bsc, _ = fb
    em = em * m_start
    S = lat.n_states
    n = len(slots)
    ar = slot_arcs(slots, lat)
    alpha_aug = np.zeros((T + 1, S + 2))
    alpha_aug[1:, :S] = ahat
    alpha_aug[0, S] = 1.0                                  # START
    A_aug = np.concatenate([[0.0], Asc])
    eb_aug = np.zeros((T + 1, S + 2))
    eb_aug[:T, :S] = em * bhat
    eb_aug[T, S + 1] = 1.0                                 # END
    B_aug = np.concatenate([Bsc, [0.0]])
    lab_ext = np.concatenate([lat.lab, [BLANK, BLANK]])    # virtual START / END carry no label
    tok_ext = np.concatenate([lat.is_tok, [False, False]])
    in_lo, in_hi = np.searchsorted(ar.in_slot, np.arange(n)), np.searchsorted(ar.in_slot, np.arange(n), "right")
    out_lo, out_hi = np.searchsorted(ar.out_slot, np.arange(n)), np.searchsorted(ar.out_slot, np.arange(n), "right")
    # the two ends of the utterance, for insertions before the first / after the last sound
    lead = np.flatnonzero(lat.src == 0)                    # successors of the leading blank
    head_src = np.concatenate([[S], [0]]).astype(np.int64)                 # START, leading blank
    head_w = np.zeros(2)
    head_dst = np.concatenate([lat.dst[lead], [S + 1] if np.isfinite(lat.fin[0]) else []]).astype(np.int64)
    head_dw = np.concatenate([lat.w[lead], [lat.fin[0]] if np.isfinite(lat.fin[0]) else []])
    tail = np.flatnonzero(np.isfinite(lat.fin))
    tail_src, tail_w = tail.astype(np.int64), lat.fin[tail]
    # an empty reference path (every slot skippable) can also precede a trailing insertion
    start_ok = all(sl.skippable for sl in slots)
    if start_ok:
        tail_src = np.concatenate([tail_src[tail_src != 0], [0, S]]).astype(np.int64)
        g_all = sum(sl.skip for sl in slots)
        tail_w = np.concatenate([lat.fin[tail[tail != 0]], [g_all, g_all]])

    def arcs_in(pos):
        if isinstance(pos, tuple):
            g = pos[1]
            if g < 0:
                return head_src, head_w
            if g >= n - 1:
                return tail_src, tail_w
            pos = g + 1
        return ar.in_src[in_lo[pos]:in_hi[pos]], ar.in_w[in_lo[pos]:in_hi[pos]]

    def arcs_out(pos):
        if isinstance(pos, tuple):
            g = pos[1]
            if g < 0:
                return head_dst, head_dw
            if g >= n - 1:
                return np.array([S + 1], dtype=np.int64), np.zeros(1)
            pos = g
        return ar.out_dst[out_lo[pos]:out_hi[pos]], ar.out_w[out_lo[pos]:out_hi[pos]]

    logc = np.diff(A_aug)
    leb = tab[:, V] - logc
    scale = Asc + B_aug[1:]
    res = np.full(R, NEG_INF)
    widest = max(len(arcs_in(pos)[0]) + len(arcs_out(pos)[0]) for pos in {q[0] for q in queries})
    step = max(1, int(_BUDGET // max(1, T * widest)))
    lae = np.logaddexp
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for a in range(0, R, step):
            part = queries[a:a + step]
            r = len(part)
            K = max(len(ids) for _, ids in part)
            ids_pad = np.zeros((r, K), dtype=np.int64)
            valid = np.zeros((r, K), dtype=bool)
            for j, (_, ids) in enumerate(part):
                ids_pad[j, :len(ids)] = ids
                valid[j, :len(ids)] = True
            last = valid.sum(1) - 1
            first_id, last_id = ids_pad[:, 0], ids_pad[np.arange(r), last]
            # entry arcs: a predecessor token state with the chain's first label needs a blank
            rows, src, w = [], [], []
            for j, (pos, _) in enumerate(part):
                s_, w_ = arcs_in(pos)
                rows.append(np.full(len(s_), j))
                src.append(s_)
                w.append(w_)
            rows, src, w = np.concatenate(rows), np.concatenate(src), np.concatenate(w)
            keep = ~(tok_ext[src] & (lab_ext[src] == first_id[rows]))
            starts = np.searchsorted(rows, np.arange(r))
            inj = np.log(np.add.reduceat(alpha_aug[:T][:, src] * (np.exp(w) * keep), starts, axis=1))   # [T, r]
            # exit arcs: from the chain's last blank anywhere, from its last token only to another label
            rows, dst, w = [], [], []
            for j, (pos, _) in enumerate(part):
                d_, w_ = arcs_out(pos)
                rows.append(np.full(len(d_), j))
                dst.append(d_)
                w.append(w_)
            rows, dst, w = np.concatenate(rows), np.concatenate(dst), np.concatenate(w)
            keep = ~(tok_ext[dst] & (lab_ext[dst] == last_id[rows]))
            starts = np.searchsorted(rows, np.arange(r))
            M = eb_aug[1:][:, dst] * np.exp(w)
            out_blk = np.log(np.add.reduceat(M, starts, axis=1))
            out_tok = np.log(np.add.reduceat(M * keep, starts, axis=1))
            direct = ids_pad[:, 1:] != ids_pad[:, :-1] if K > 1 else None
            Wc = np.full((r, K), NEG_INF)
            Bc = np.full((r, K), NEG_INF)
            occ = np.empty((T, r))
            ar_r = np.arange(r)
            for t in range(T):
                et = np.where(valid, tab[t][ids_pad], NEG_INF) - logc[t]
                Wn = np.empty((r, K))
                Wn[:, 0] = lae(Wc[:, 0], inj[t])
                if K > 1:
                    Wn[:, 1:] = lae(Wc[:, 1:], lae(np.where(direct, Wc[:, :-1], NEG_INF), Bc[:, :-1]))
                Wn += et
                Bn = lae(Bc, Wc) + leb[t]
                Wc, Bc = Wn, Bn
                occ[t] = lae(Wc[ar_r, last] + out_tok[t], Bc[ar_r, last] + out_blk[t])
            res[a:a + r] = _lse_cols(occ + scale[:, None])
    bad = np.flatnonzero(~np.isfinite(res))
    if len(bad):
        res[bad] = exact_chain_scores(lp, slots, [queries[j] for j in bad])
    return res


# ----------------------------------------------------------------------------- candidate table

@lru_cache(maxsize=None)
def candidates(lang: str, vowel: bool) -> tuple[str, ...]:
    """Sounds of the language of one type (vowel / consonant) that the feature table covers."""
    from .coach import inventory

    return tuple(c for c in inventory(lang) if A.covered(c) and (A.features(c)["type"] == "vowel") == vowel)


def is_vowel_sound(ipa: str) -> bool | None:
    return (A.features(ipa)["type"] == "vowel") if A.covered(ipa) else None


@dataclass
class Table:
    """Per reference sound: candidate sounds and the log-likelihood of the utterance with that
    candidate at the position. names[i][0] is the expected sound; `n_alt[i]` accepted
    alternatives follow it (with their log-priors in `alt_w[i]`), then the other sounds of the
    language of the same type."""
    lang: str
    names: list[list[str]]
    L: list[np.ndarray]
    n_alt: list[int]
    alt_w: list[list[float]]
    n_frames: int = 0

    def index(self, i: int, ipa: str) -> int | None:
        try:
            return self.names[i].index(ipa)
        except ValueError:
            return None

    def expected_side(self, i: int, against: str | None = None) -> float:
        """log-likelihood of "the expected sound or one of its accepted alternatives, but not
        `against`" at sound i."""
        v = [self.L[i][0]] if self.names[i][0] != against else []
        for k in range(self.n_alt[i]):
            if self.names[i][1 + k] != against:
                v.append(self.L[i][1 + k] + self.alt_w[i][k])
        return float(np.logaddexp.reduce(v)) if v else NEG_INF

    def competitors(self, i: int, alts: bool = False) -> tuple[list[str], np.ndarray]:
        """(names, log-likelihoods) of the other sounds of the language at sound i, best first.
        The accepted alternatives of the position are left out unless alts=True."""
        names, L = self.names[i], self.L[i]
        lo = 1 if alts else 1 + self.n_alt[i]
        idx = sorted(range(lo, len(names)), key=lambda k: -L[k])
        return [names[k] for k in idx], (L[idx] if idx else np.zeros(0))


def build_table(lpa: np.ndarray, ref, idx=None, extra: dict | None = None, exact: bool = False) -> Table:
    """Candidate table of `ref` on the adapted log-posteriors `lpa`. idx: the sound indices to
    fill (default all; others get empty rows). extra: {sound index: [more candidate sounds]}."""
    slots = slots_from_reference(ref)
    n = len(ref.phones)
    todo = range(n) if idx is None else sorted(set(int(i) for i in idx))
    names: list[list[str]] = [[] for _ in range(n)]
    n_alt, alt_w = [0] * n, [[] for _ in range(n)]
    queries, owner = [], []
    for i in todo:
        p = ref.phones[i]
        nm = [p.ipa]
        for a, w in p.alts:
            if a and a not in nm:
                nm.append(a)
                alt_w[i].append(float(w))
        n_alt[i] = len(nm) - 1
        v = is_vowel_sound(p.ipa)
        pool = list(candidates(ref.lang, v)) if v is not None else []
        for c in pool + list((extra or {}).get(i, ())):
            if c not in nm:
                nm.append(c)
        names[i] = nm
        for c in nm:
            queries.append((i, tuple(to_ids(c))))
            owner.append(i)
    vals = chain_scores(lpa, slots, queries, exact=exact)
    L: list[np.ndarray] = [np.zeros(0) for _ in range(n)]
    owner = np.asarray(owner, dtype=np.int64)
    for i in todo:
        L[i] = vals[owner == i]
    return Table(ref.lang, names, L, n_alt, alt_w, int(lpa.shape[0]) if np.ndim(lpa) == 2 else 0)


def table(result, exact: bool = False) -> Table:
    """The candidate table of a SentenceResult from Scorer.score (computed once, then cached on
    the result)."""
    c = getattr(result, "_pronunciada", None)
    if c is None or c.get("lpa") is None:
        raise ValueError("result has no cached evidence (was it produced by Scorer.score?)")
    key = "contrast_table_exact" if exact else "contrast_table"
    if c.get(key) is None:
        c[key] = build_table(c["lpa"], c["ref"], exact=exact)
    return c[key]


# ----------------------------------------------------------------------------- calibration

@lru_cache(maxsize=1)
def params() -> dict:
    """Fitted calibration (pronunciada/data/coach/contrast.json, bench/sound_feedback/fit.py);
    {} when not shipped: probabilities then use the raw margin with slope 1."""
    p = resources.files("pronunciada").joinpath("data/coach/contrast.json")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError):
        return {}


def _sig(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 60.0), -60.0)))


def pair_prob(lang: str, expected: str, against: str, margin: float, named: bool = True) -> float:
    """Calibrated P(expected | expected or against) from the raw margin."""
    P = params().get("langs", {}).get(lang) or params().get("default") or {}
    g = P.get("named" if named else "open") or {}
    m = max(min(float(margin), MARGIN_CLIP), -MARGIN_CLIP)
    b = g.get("bias", 0.0) + (g.get("pairs") or {}).get(f"{expected}>{against}", 0.0)
    return _sig(g.get("slope", 1.0) * m + b)


def contrast(result, word_index: int, phone_index: int, against: str | None = None) -> dict:
    """See the module docstring. Raises ValueError for a competitor that is not written in the
    model's symbols or equals the expected sound."""
    c = getattr(result, "_pronunciada", None)
    if c is None or c.get("lpa") is None:
        raise ValueError("result has no cached evidence (was it produced by Scorer.score?)")
    ref = c["ref"]
    if not 0 <= word_index < len(ref.words):
        raise IndexError(f"word_index {word_index} out of range")
    p0, p1 = ref.words[word_index].phones
    if not 0 <= phone_index < p1 - p0:
        raise IndexError(f"phone_index {phone_index} out of range for word {word_index}")
    i = p0 + phone_index
    T = table(result)
    exp = T.names[i][0]
    if against is not None:
        from .text.ipa import is_valid, normalize

        ag = normalize(against) if not is_valid(against) else against
        if not ag or not is_valid(ag):
            raise ValueError(f"{against!r} is not written in the model's sound symbols")
        if ag == exp:
            raise ValueError("`against` is the expected sound itself")
        k = T.index(i, ag)
        if k is None:                       # outside the language's inventory: score that one chain
            lc = float(chain_scores(c["lpa"], slots_from_reference(ref), [(i, tuple(to_ids(ag)))])[0])
        else:
            lc = float(T.L[i][k])
        m = T.expected_side(i, ag) - lc
        named = True
    else:
        from .sound_evidence import heard_evidence

        he = heard_evidence(T.names[i], T.L[i], T.n_alt[i], T.alt_w[i], ref.lang) if T.names[i] else None
        if he is None:
            return {"expected": exp, "against": None, "prob": None, "margin": None, "named": False}
        ag, named = he["heard"], False
        m = -he["m_exp"]
    m = float(m) if np.isfinite(m) else (MARGIN_CLIP if m > 0 else -MARGIN_CLIP)
    return {"expected": exp, "against": ag, "prob": round(pair_prob(ref.lang, exp, ag, m, named), 4),
            "margin": round(m, 3), "named": named}


__all__ = ["contrast", "table", "build_table", "chain_scores", "exact_chain_scores", "Table", "pair_prob",
           "candidates"]
