# C++ core against Python: es (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 40 FLEURS train clips (8.2 minutes, 1054 words, 5260 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-es.bin` (7.64 MB).

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

Words re-scored against their other readings (round 20) by the Python side: 1.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 5.25e-03.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 40 | 1.13e-03 | 2.84e-05 | 1 |
| sentence: total (0-1) | 40 | 1.11e-16 | 2.78e-18 | 0 |
| sentence: nativeness | 40 | 1.12e-15 | 2.88e-16 | 0 |
| word score (0-10) | 1054 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 5260 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1054 | 8.94e-04 | 1.85e-06 | 3 |
| word: sounds | 1054 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1054 | 4.73e-07 | 5.03e-09 | 0 |
| word: stress | 622 | 2.52e-03 | 8.39e-06 | 5 |
| sound probability | 5260 | 1.36e-04 | 2.58e-08 | 1 |
| sound: lenient | 5260 | 8.09e-05 | 1.54e-08 | 0 |
| sound: strict | 5260 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 623 | 5.25e-03 | 2.18e-05 | 8 |
| timestamps | 17270 | | | 0 |
| "heard instead" | 5260 | | | 0 |

## Where the differences come from

37 of 40 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **over the tolerance on 1 clips** (largest difference 1.13e-03).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 40 | 1.13e-03 | 2.84e-05 | 1 |
| sentence: total (0-1) | 40 | 1.11e-16 | 2.78e-18 | 0 |
| sentence: nativeness | 40 | 1.12e-15 | 2.88e-16 | 0 |
| word score (0-10) | 1054 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 5260 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1054 | 1.04e-06 | 1.04e-08 | 0 |
| word: sounds | 1054 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1054 | 4.73e-07 | 5.03e-09 | 0 |
| word: stress | 622 | 1.21e-06 | 3.20e-08 | 0 |
| sound probability | 5260 | 1.36e-04 | 2.58e-08 | 1 |
| sound: lenient | 5260 | 8.09e-05 | 1.54e-08 | 0 |
| sound: strict | 5260 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 623 | 1.75e-06 | 1.24e-07 | 0 |
| timestamps | 17270 | | | 0 |
| "heard instead" | 5260 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 3 of 40 clips its own probabilities move by more than 0.0001, by up to 0.0066.

Clips over the tolerance, largest difference in any probability:

| clip | C++ against Python | C++ against Python with direct correlation | Python against itself, one part in a million louder |
|---|---|---|---|
| `fleurs-es-train-1086044448655992580` | 5.25e-03 | 3.39e-07 | 6.52e-03 |
| `fleurs-es-train-10063558363705353521` | 1.13e-03 | 1.13e-03 | 6.57e-03 |
| `fleurs-es-train-10793939144747160663` | 1.08e-03 | 4.34e-07 | 2.30e-06 |

Gate: every probability within 0.0001 of Python with the correlation summed directly: **FAIL**.

## How far this configuration is from the default product

Python against Python: the configuration above compared with `Scorer(lang, frontend=False)` and nothing switched off. "Over the tolerance" counts values that differ by more than 0.0001.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 40 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 40 | 0.00e+00 | 0.00e+00 | 0 |
| word score (0-10) | 1054 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 5260 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1054 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1054 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1054 | 0.00e+00 | 0.00e+00 | 0 |
| word: stress | 622 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 5260 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 5260 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 5260 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 623 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 17270 | | | 0 |
| "heard instead" | 5260 | | | 0 |
