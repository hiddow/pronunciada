"""CHAT parser, cleaner, trimming and selection of bench/learners/l3hk.py (invented snippets only)."""
import numpy as np
import pytest

from bench.learners.l3hk import clean_line, parse_sub, select, trim_span

B = "\x15"


def test_parse_sub_joins_continuations_and_reads_bullets():
    txt = ("@Begin\n@Participants:\tSUB X Subject\n"
           f"*SUB:\tle chat mange [^ eng: the\n\tfish] . {B}0_2500{B}\n"
           "%mor:\tdet|le n|chat\n"
           f"*SUB:\tel perro corre . {B}2500_6000{B}\n"
           "*SUB:\tsin marca .\n@End\n")
    u = parse_sub(txt)
    assert [x[0] for x in u] == ["le chat mange [^ eng: the fish] .", "el perro corre .", "sin marca ."]
    assert [(x[1], x[2]) for x in u] == [(0, 2500), (2500, 6000), (None, None)]


@pytest.mark.parametrize("raw,lang,clean", [
    ("le garçon [/] le garçon cherche [*] la grenouille .", "fr", "le garçon le garçon cherche la grenouille"),
    ("der Junge sucht [* pn, sucht] den Frosch . [+ *]", "de", "der Junge sucht den Frosch"),
    ("die [* das, gender] Kind schläft im Bett.", "de", "die Kind schläft im Bett"),
    ("<el niño> [//] el niño ve (.) la &lana .", "es", "el niño el niño ve la lana"),
    ("&&jeu le chien dort (..) bien .", "fr", "jeu le chien dort bien"),
    ("y &-eh el perro &=ríe salta 0el muro .", "es", "y el perro salta muro"),
    ("ensui(te) le gar(çon) part .", "fr", "ensui le gar part"),
    ("“au-revoir” dit le garçon, à la grenouille .", "fr", "au-revoir dit le garçon à la grenouille"),
    ("el niño llama : ven aquí!", "es", "el niño llama ven aquí"),
    ("Frogge@n springt in das Wasser.", "de", "Frogge springt in das Wasser"),
    ("so:: lange sucht der Hund.", "de", "so lange sucht der Hund"),
    ("+\" vamos a casa +\"/.", "es", "vamos a casa"),
    # fillers per language
    ("euh le chat hum er mange ah .", "fr", "le chat mange"),
    ("aeh der Hund ähm sucht er oh .", "de", "der Hund sucht er oh"),
    ("eh el gato er hmm come .", "es", "el gato come"),
])
def test_clean_line(raw, lang, clean):
    out, why = clean_line(raw, lang)
    assert why == "" and out == clean


@pytest.mark.parametrize("raw,reason", [
    ("le chat xxx la souris .", "unintelligible"),
    ("yyy .", "unintelligible"),
    ("der Hund findet das frog@s:d .", "@s"),
    ("el niño ve el tree@s.d .", "@s"),
    ("a@:s:det Lampe und ein Bett.", "@s"),
    ("0utt [^ eng: this is the end].", "[^"),
    ("la mujer dice m@l y nada .", "@x / @l"),
    ("euh (.) hum .", "nothing left"),
])
def test_clean_line_drops(raw, reason):
    out, why = clean_line(raw, "fr")
    assert out is None and reason in why


def test_fragment_with_unsaid_part_is_not_unintelligible():
    out, why = clean_line("le gar(xxx) [//] le garçon dort .", "fr")
    assert out == "le gar le garçon dort"


def test_trim_span_keeps_0_3_s_around_speech():
    sr = 16000
    x = np.zeros(5 * sr, np.float32)
    rng = np.random.default_rng(0)
    x[2 * sr:3 * sr] = 0.1 * rng.standard_normal(sr)          # speech from 2.0 s to 3.0 s
    x += 1e-5 * rng.standard_normal(len(x)).astype(np.float32)
    a, b = trim_span(x, 0, len(x))
    assert abs(a / sr - 1.7) < 0.03 and abs(b / sr - 3.3) < 0.03
    a, b = trim_span(x, int(1.9 * sr), len(x))                 # never extends beyond the span
    assert a == int(1.9 * sr)


def test_select_evenly_spaced():
    assert select(5) == [0, 1, 2, 3, 4]
    assert select(12) == list(range(12))
    s = select(23)
    assert len(s) == 12 and s[0] == 0 and s[-1] == 22 and s == sorted(set(s))


def test_german_keeps_um_and_er():
    from bench.learners.l3hk import FILLERS

    assert "um" not in FILLERS["de"] and "er" not in FILLERS["de"] and "aeh" in FILLERS["de"]
    assert "um" in FILLERS["fr"] and "um" in FILLERS["es"] and "er" in FILLERS["fr"] and "er" in FILLERS["es"]
