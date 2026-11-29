# C++ core against the Python package: ten languages

Every language against the default product (`Scorer(lang, frontend=False)`, nothing switched off), 60 FLEURS train clips each, from the WAV file (the C++ tool's own features, speech model and adapter). Compared: the sentence probability, the four sentence scores and nativeness; per word the probability, its parts (sounds, was it said, tone, stress, length) and the 0-10 score; per syllable the tone, stress and character scores; per sound the probability, its lenient and strict forms, the 0-2 score and the length probability; every timestamp and "heard instead". Tolerance 1e-4.

The reference is Python with one change made inside `scripts/cpp_parity.py` only: the pitch tracker's correlation summed directly instead of through NumPy's single-precision FFT, whose rounding noise decides the pitch in digital silence (see `results/cpp_parity_zh.md`). The column "against the unchanged package" is the comparison without that change; "Python unstable" counts the clips on which the unchanged package itself moves by more than 1e-4 when the recording is one part in a million louder.

| language | clips | values compared | largest difference | values over 1e-4 | clips within 1e-4 of the unchanged package | Python unstable |
|---|---|---|---|---|---|---|
| English | 60 | 28,808 | 1.3e-06 | none | 59 of 60 | 2 |
| German | 60 | 33,668 | 5.4e-04 | sound score (0-2): 1 value at 5.4e-04 | 52 of 60 | 6 |
| Spanish | 60 | 37,542 | 1.7e-06 | none | 59 of 60 | 3 |
| French | 60 | 29,272 | 1.1e-03 | sound score (0-2): 1 value at 1.1e-03 | 59 of 60 | 0 |
| Italian | 60 | 35,726 | 2.1e-06 | none | 52 of 60 | 6 |
| Japanese | 60 | 36,913 | 6.3e-03 | sound: length: 1 value at 6.3e-03 | 59 of 60 | 1 |
| Korean | 60 | 29,452 | 2.6e-06 | none | 60 of 60 | 0 |
| Portuguese | 60 | 31,678 | 1.7e-06 | none | 56 of 60 | 2 |
| Russian | 60 | 32,820 | 2.1e-04 | sound probability: 1 value at 2.1e-04, sound: lenient: 1 value at 1.2e-04 | 47 of 60 | 14 |
| Mandarin | 60 | 29,985 | 1.3e-06 | none | 51 of 60 | 4 |
| French, short clips (carrier recordings) | 30 | 1,280 | 1.5e-06 | none | 30 of 30 | 0 |
| Spanish, prompts with numbers | 40 | 26,741 | 1.1e-03 | sentence: prosody (0-1): 1 value at 1.1e-03, sound probability: 1 value at 1.4e-04 | 37 of 40 | 3 |

## The values over 1e-4

Every one was checked with `scripts/cpp_flip_check.py`: the clip is scored by Python again with the C++ tool's adapted frame posteriors put in place of its own, everything else unchanged. On every one of these clips Python then gives the C++ numbers (largest remaining difference 2.5e-6). So the ported code is exact there too; what differs is the speech model's output in its last bits (at most 4.6e-5 in a log-posterior: ONNX Runtime 1.28.2, which sherpa-onnx pins, against the Python package's 1.32.0, and the order of the sums in the adapter), and on these few sounds that is enough to move a tree branch (German, French, Russian, Spanish) or the length channel's thresholds (Japanese; there the unchanged package itself moves by the same 6.3e-3 when the recording is one part in a million louder).

| clip | value | C++ against Python | C++ against Python on the C++ posteriors |
|---|---|---|---|
| `fleurs-de-train-13993343083184598341` | a sound's 0-2 score | 5.4e-4 | 5.2e-7 (largest of any output) |
| `fleurs-fr-train-1221853642798676695` | a sound's 0-2 score | 1.1e-3 | 0 |
| `fleurs-ru-train-11537573224966048001` | a vowel's probability | 2.1e-4 | 1.9e-6 |
| `fleurs-ja-train-16839407793754876766` | a sound's length probability | 6.3e-3 | 2.5e-6 |
| `fleurs-es-train-10063558363705353521` (numbers) | a sound's probability | 1.4e-4 | 1.8e-6 |

Per-language reports: `results/cpp_parity_<lang>.md`.
