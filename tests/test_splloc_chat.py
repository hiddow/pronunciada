"""CHAT parser and cleaner of bench/learners/splloc.py (invented Spanish snippets, no corpus data)."""
import pytest

from bench.learners.splloc import clean_line, parse_chat

B = "\x15"

CHAT = (
    "@UTF8\n@Begin\n@Languages:\tspa, eng\n"
    "@Participants:\tC99 Participant, NTV Investigator\n"
    "@ID:\tspa, eng|TEST|C99||female|||Participant|||\n"
    f"*C99:\tel perro come pan . {B}1000_2500{B}\n"
    "%mor:\tdet|el noun|perro verb|comer noun|pan .\n"
    f"*NTV:\tmuy bien . {B}2600_3000{B}\n"
    "*C99:\tla niña juega en\n"
    f"\tel parque con su gato . {B}3100_6200{B}\n"
    "%com:\tlong line\n"
    "*C99:\tsin marca de tiempo .\n"
    "@End\n"
)


def test_parse_chat_tiers_bullets_and_continuations():
    part, other, utts = parse_chat(CHAT)
    assert part == ["C99"] and other == ["NTV"]
    mine = [u for u in utts if u.speaker in part]
    assert [u.text for u in mine] == ["el perro come pan .", "la niña juega en el parque con su gato .",
                                      "sin marca de tiempo ."]
    assert [(u.start_ms, u.end_ms) for u in mine] == [(1000, 2500), (3100, 6200), (None, None)]
    inv = [u for u in utts if u.speaker in other]
    assert len(inv) == 1 and (inv[0].start_ms, inv[0].end_ms) == (2600, 3000)


@pytest.mark.parametrize("raw,clean", [
    ("el gato duerme .", "el gato duerme"),
    ("<la niña> [//] la niña pinta un cuadro .", "la niña la niña pinta un cuadro"),
    ("y [/] y busca su gato (.) en el jardín .", "y y busca su gato en el jardín"),
    ("el perro persegüió [: persiguió] [*] al gato .", "el perro persegüió al gato"),
    ("+, &-eh luego &=laughs salió corriendo +/.", "luego salió corriendo"),
    ("la gata se escondió [?] (..) detrás +...", "la gata se escondió detrás"),
    ("su amiga pintó un sol@n muy grande .", "su amiga pintó un sol muy grande"),
    ("el tren sal(ió) [/] salió tarde .", "el tren sal salió tarde"),
    ("comió 0el pescado en el comedor .", "comió pescado en el comedor"),
    ("juega con video+juegos en Nueva_York .", "juega con video juegos en Nueva York"),
    ("estaba muy cansa:da y triste .", "estaba muy cansada y triste"),
    ("+\" vamos a la playa +\"/.", "vamos a la playa"),
    ("la casa es bonita . [+ imit]", "la casa es bonita"),
    ("<que viene> [= el tren] y nos vamos .", "que viene y nos vamos"),
    ("&~pen pintó [: pintó] una flor .", "pintó una flor"),
    # a fragment whose unsaid rest is marked (xxx) keeps the spoken part, like any shortening
    ("la ni(xxx) [//] la niña duerme .", "la ni la niña duerme"),
    ("<se que(xxx)> [//] se quedó en casa .", "se que se quedó en casa"),
    # fillers written without & are removed as whole tokens, case-insensitive
    ("euh el gato Eh salta ehm al muro .", "el gato salta al muro"),
    ("y um mm la niña ah llora er erm hm em uh .", "y la niña llora"),
    ("okey bueno pues el perro come .", "okey bueno pues el perro come"),
    ("ahora hemos ehmm comido .", "ahora hemos ehmm comido"),
])
def test_clean_line_keeps_what_was_said(raw, clean):
    out, why, _ = clean_line(raw)
    assert why == "" and out == clean


@pytest.mark.parametrize("raw,reason", [
    ("el gato xxx en la casa .", "unintelligible"),
    ("la niña (.) xxx [//] duerme .", "unintelligible"),
    ("yyy yyy .", "unintelligible"),
    ("www .", "unintelligible"),
    ("el gato es very@s:eng bonito .", "@s"),
    ("el perro cute@s y grande .", "@s"),
    ("[- eng] what is this ?", "precode"),
    ("al gato le gusta [^ eng: to sleep] +/.", "[^"),
    ("a las doce heur@x llegó .", "@x"),
    ("&-eh (.) +/.", "nothing left"),
    ("euh eh (.) mm .", "nothing left"),
])
def test_clean_line_drops(raw, reason):
    out, why, _ = clean_line(raw)
    assert out is None and reason in why
