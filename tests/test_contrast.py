"""Strict contrast evidence (pronunciada.contrast): the stitched chain likelihoods equal the
explicit lattices, brute force on tiny inputs, and the table / probability helpers."""
import itertools

import numpy as np
import pytest

from pronunciada import contrast as C
from pronunciada.align import emission_table, forward_log
from pronunciada.lattice import Slot, build_lattice, slots_from_reference
from pronunciada.text.ipa import to_ids
from pronunciada.types import RefPhone, RefSyllable, RefWord, Reference

TOKS = [4, 5, 6]


def rand_lp(rng, T, peaky=2.0):
    x = rng.standard_normal((T, 127)) * peaky
    x[:, 0] += 1.5
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def rand_slots(rng, n, max_len=2, p_skip=0.4, max_alts=2):
    slots = []
    for _ in range(n):
        alts = [(tuple(int(t) for t in rng.choice(TOKS, size=rng.integers(1, max_len + 1))), 0.0, 0)]
        seen = {alts[0][0]}
        for _k in range(int(rng.integers(0, max_alts + 1))):
            ids = tuple(int(t) for t in rng.choice(TOKS, size=rng.integers(1, max_len + 1)))
            if ids in seen:
                continue
            seen.add(ids)
            alts.append((ids, float(-rng.random() * 2), len(alts)))
        skip = float(-rng.random() * 2) if rng.random() < p_skip else -np.inf
        slots.append(Slot(alts, skip))
    return slots


def test_stitched_equals_explicit_lattices():
    """Random lattices with alternatives, skippable neighbours and repeated labels (three token
    ids only, so identical neighbours are frequent): every query matches the explicit lattice."""
    rng = np.random.default_rng(0)
    for trial in range(40):
        n = int(rng.integers(1, 6))
        slots = rand_slots(rng, n)
        T = int(rng.integers(2 * n + 2, 4 * n + 8))
        lp = rand_lp(rng, T)
        queries = []
        for i in range(n):
            for L in (1, 2, 3):
                queries.append((i, tuple(int(t) for t in rng.choice(TOKS, size=L))))
        fast = C.chain_scores(lp, slots, queries)
        exact = C.exact_chain_scores(lp, slots, queries)
        ok = np.isfinite(exact)
        assert np.array_equal(np.isfinite(fast), ok), trial
        np.testing.assert_allclose(fast[ok], exact[ok], rtol=0, atol=1e-8, err_msg=str(trial))


def test_brute_force_one_slot():
    """One slot, T = 4: the chain likelihood is the sum over all frame labelings that collapse
    to the chain."""
    rng = np.random.default_rng(1)
    lp = rand_lp(rng, 4)
    blank = np.logaddexp(lp[:, 0], lp[:, 3])
    for ids in ((4,), (4, 5), (5, 5), (4, 5, 4)):
        tot = -np.inf
        for lab in itertools.product(["B"] + TOKS, repeat=4):
            out, prev = [], None
            for l in lab:
                if l != prev and l != "B":
                    out.append(l)
                prev = l
            if tuple(out) == ids:
                tot = np.logaddexp(tot, sum(blank[t] if l == "B" else lp[t, l] for t, l in enumerate(lab)))
        got = C.chain_scores(lp, [Slot([((6,), 0.0, 0)])], [(0, ids)])[0]
        assert got == pytest.approx(tot, abs=1e-9)


def test_canonical_chain_is_the_lattice_itself():
    rng = np.random.default_rng(2)
    slots = [Slot([((t,), 0.0, 0)]) for t in (4, 5, 6, 4)]
    lp = rand_lp(rng, 14)
    L_can = forward_log(build_lattice(slots), emission_table(lp))[0]
    got = C.chain_scores(lp, slots, [(i, sl.alts[0][0]) for i, sl in enumerate(slots)])
    np.testing.assert_allclose(got, L_can, atol=1e-9)


def test_too_short_audio_and_empty_queries():
    rng = np.random.default_rng(3)
    slots = [Slot([((4,), 0.0, 0)]), Slot([((4,), 0.0, 0)]), Slot([((5,), 0.0, 0)])]
    assert len(C.chain_scores(rand_lp(rng, 5), slots, [])) == 0
    lp = rand_lp(rng, 3)                     # 4 4 5 needs 4 frames; replacing slot 1 by 6 needs 3
    got = C.chain_scores(lp, slots, [(1, (6,)), (1, (4,))])
    exact = C.exact_chain_scores(lp, slots, [(1, (6,)), (1, (4,))])
    assert np.isfinite(got[0]) and got[0] == pytest.approx(exact[0], abs=1e-8)
    assert not np.isfinite(got[1]) and not np.isfinite(exact[1])


def _ref(phones, lang="en", alts=None):
    """One word, one syllable per vowel-less toy reference: every sound its own syllable."""
    r = Reference(lang, " ".join(phones))
    for i, p in enumerate(phones):
        r.phones.append(RefPhone(p, 0, i, True, list((alts or {}).get(i, []))))
        r.syllables.append(RefSyllable(0, (i, i + 1)))
    r.words.append(RefWord("w", (0, len(phones)), (0, len(phones))))
    return r


def _peaky(seq, frames=3, strength=8.0):
    """Posteriors that say `seq` (list of IPA sounds), each for `frames` frames, blank between."""
    rows = []
    for s in seq:
        ids = to_ids(s)
        for tid in ids:
            x = np.zeros(127)
            x[tid] = strength
            rows += [x] * frames
        b = np.zeros(127)
        b[0] = strength
        rows.append(b)
    x = np.array(rows)
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def test_table_and_named_contrast_on_synthetic_speech():
    said = ["s", "i", "t"]
    lp = _peaky(said)
    ref = _ref(["s", "ɪ", "t"])                       # the reference expects ɪ, the audio has i
    T = C.build_table(lp, ref)
    assert T.names[1][0] == "ɪ" and "i" in T.names[1]
    names, L = T.competitors(1)
    assert names[0] == "i" and L[0] == max(L)
    m = T.expected_side(1, "i") - T.L[1][T.index(1, "i")]
    assert m < -5
    assert C.pair_prob("en", "ɪ", "i", m) < 0.05
    # the mirror image: the audio has what the reference expects
    T2 = C.build_table(lp, _ref(["s", "i", "t"]))
    m2 = T2.expected_side(1, "ɪ") - T2.L[1][T2.index(1, "ɪ")]
    assert m2 == pytest.approx(-m, abs=1e-6)
    assert C.pair_prob("en", "i", "ɪ", m2) > 0.95
    # the exact pass gives the same table
    T3 = C.build_table(lp, ref, exact=True)
    for a, b in zip(T.L, T3.L):
        np.testing.assert_allclose(a, b, atol=1e-7)


def test_expected_side_keeps_alternatives_but_not_the_competitor():
    lp = _peaky(["s", "ə", "t"])
    ref = _ref(["s", "ɪ", "t"], alts={1: [("ə", -0.5), ("i", -1.0), ("", -2.0)]})
    T = C.build_table(lp, ref)
    assert T.names[1][:3] == ["ɪ", "ə", "i"] and T.n_alt[1] == 2
    # against i: the accepted ə keeps the expected side strong although ɪ itself was not said
    assert T.expected_side(1, "i") - T.L[1][T.index(1, "i")] > 5
    # against ə itself: the alternative is taken out of the expected side
    assert T.expected_side(1, "ə") - T.L[1][T.index(1, "ə")] < -5
    # the open case never offers an accepted alternative as the competitor
    assert not {"ɪ", "ə", "i"} & set(T.competitors(1)[0])
    assert T.competitors(1, alts=True)[0][0] == "ə"


def test_pair_prob_is_monotone_and_clipped():
    p = [C.pair_prob("en", "ɪ", "i", m) for m in (-100, -40, -3, 0, 3, 40, 100)]
    assert p == sorted(p) and p[0] == p[1] and p[-1] == p[-2]
    assert 0.0 <= p[0] < 0.01 and 0.99 < p[-1] <= 1.0


def test_insertion_queries_equal_explicit_lattices():
    """A chain inserted between two sounds, before the first or after the last: stitched equals
    the explicit lattice with the extra (non-skippable) slot."""
    rng = np.random.default_rng(5)
    for trial in range(40):
        n = int(rng.integers(1, 6))
        slots = rand_slots(rng, n)
        T = int(rng.integers(2 * n + 4, 4 * n + 10))
        lp = rand_lp(rng, T)
        queries = []
        for g in range(-1, n):
            for L in (1, 2):
                queries.append((("ins", g), tuple(int(t) for t in rng.choice(TOKS, size=L))))
        fast = C.chain_scores(lp, slots, queries)
        exact = C.exact_chain_scores(lp, slots, queries)
        ok = np.isfinite(exact)
        assert np.array_equal(np.isfinite(fast), ok), trial
        np.testing.assert_allclose(fast[ok], exact[ok], rtol=0, atol=1e-8, err_msg=str(trial))
