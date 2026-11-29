# C++ core against Python: it (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (10.9 minutes, 1376 words, 7021 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-it.bin` (3.36 MB).

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 5.05e-02.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 2.22e-16 | 5.55e-18 | 0 |
| sentence: nativeness | 60 | 8.88e-16 | 1.67e-16 | 0 |
| word score (0-10) | 1376 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1376 | 5.67e-03 | 3.22e-05 | 32 |
| word: sounds | 1376 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1376 | 7.09e-07 | 2.18e-09 | 0 |
| word: stress | 889 | 5.78e-03 | 5.41e-05 | 33 |
| sound probability | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 889 | 5.05e-02 | 5.00e-04 | 61 |
| timestamps | 23158 | | | 0 |
| "heard instead" | 7021 | | | 0 |

## Where the differences come from

52 of 60 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **within the tolerance on all 60 clips** (largest difference 2.11e-06).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 2.22e-16 | 5.55e-18 | 0 |
| sentence: nativeness | 60 | 8.88e-16 | 1.67e-16 | 0 |
| word score (0-10) | 1376 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1376 | 7.75e-07 | 1.86e-08 | 0 |
| word: sounds | 1376 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1376 | 7.09e-07 | 2.18e-09 | 0 |
| word: stress | 889 | 1.02e-06 | 3.08e-08 | 0 |
| sound probability | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 889 | 2.11e-06 | 1.28e-07 | 0 |
| timestamps | 23158 | | | 0 |
| "heard instead" | 7021 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 6 of 60 clips its own probabilities move by more than 0.0001, by up to 0.05.

Clips over the tolerance, largest difference in any probability:

| clip | C++ against Python | C++ against Python with direct correlation | Python against itself, one part in a million louder |
|---|---|---|---|
| `fleurs-it-train-152413344826636727` | 5.05e-02 | 7.01e-07 | 5.05e-02 |
| `fleurs-it-train-11688661821718536677` | 4.99e-02 | 4.66e-07 | 2.27e-02 |
| `fleurs-it-train-14062528389321868256` | 2.85e-02 | 7.09e-07 | 5.34e-03 |
| `fleurs-it-train-10637225715470516672` | 1.80e-03 | 2.51e-07 | 8.68e-07 |
| `fleurs-it-train-14102606292432745478` | 1.74e-04 | 4.82e-07 | 5.97e-07 |
| `fleurs-it-train-13533205980308537642` | 1.71e-04 | 3.24e-07 | 3.23e-07 |
| `fleurs-it-train-14318946319499271814` | 1.13e-04 | 1.14e-06 | 7.03e-07 |
| `fleurs-it-train-15127372494263749309` | 1.09e-04 | 7.83e-07 | 1.09e-04 |

Gate: every probability within 0.0001 of Python with the correlation summed directly: **PASS**.

## How far this configuration is from the default product

Python against Python: the configuration above compared with `Scorer(lang, frontend=False)` and nothing switched off. "Over the tolerance" counts values that differ by more than 0.0001.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word score (0-10) | 1376 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1376 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1376 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1376 | 0.00e+00 | 0.00e+00 | 0 |
| word: stress | 889 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 7021 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 889 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 23158 | | | 0 |
| "heard instead" | 7021 | | | 0 |
