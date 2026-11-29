"""English spellings with an apostrophe in place of a letter (bless'd, o'er, heav'n)."""
import pytest

from pronunciada.text.en import build


@pytest.fixture(scope="module")
def g2p():
    return build()


def phones(g2p, text):
    ref = g2p(text)
    return [" ".join(p.ipa for p in ref.phones[w.phones[0]:w.phones[1]]) for w in ref.words]


@pytest.mark.parametrize("word, want", [
    ("bless'd", "b l ɛ s t"), ("bless’d", "b l ɛ s t"),            # straight and curly apostrophe
    ("pass'd", "p æ s t"), ("wish'd", "w ɪ ʃ t"), ("address'd", "ə d ɹ ɛ s t"),      # t after a voiceless sound
    ("doom'd", "d u m d"), ("stray'd", "s t ɹ eɪ d"), ("remain'd", "ɹ ɪ m eɪ n d"),  # d otherwise
    ("lov'd", "l ə v d"), ("robb'd", "ɹ ɑ b d"), ("preferr'd", "p ɹ ə f ɜ˞ d"),      # dropped e, doubled consonant
    ("unbless'd", "ə n b l ɛ s t"), ("unweigh'd", "ə n w eɪ d"), ("miscall'd", "m ɪ s k ɔ l̴ d"),   # behind a prefix
    ("o'er", "ɔ ɹ"), ("e'en", "i n"), ("heav'n", "h ɛ v ə n"), ("whate'er", "w ə t ɛ ɹ"),
])
def test_elided_spellings(g2p, word, want):
    assert phones(g2p, word) == [want]


def test_no_letter_name_for_the_d(g2p):
    for w in ("bless'd", "abandon'd", "renown'd", "Phorcys'd"):       # the last one has an unknown stem
        assert not phones(g2p, w)[0].endswith("d i")


def test_contractions_and_possessives_are_untouched(g2p):
    assert phones(g2p, "I'd he'd they'd") == ["aɪ d", "h i d", "ð eɪ d"]
    assert phones(g2p, "it's don't o'clock") == ["ɪ t s", "d oʊ n t", "ə k l ɑ k"]
    assert phones(g2p, "James's") == ["dʒ eɪ m z ɪ z"]


def test_compound_and_ligature(g2p):
    assert phones(g2p, "wish'd-for") == ["w ɪ ʃ t f ɔ ɹ"]
    assert phones(g2p, "Æthiopia") == phones(g2p, "Ethiopia")
