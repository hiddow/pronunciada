# C++ core against Python: en (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (10.2 minutes, 1300 words, 5542 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-en.bin` (9.00 MB).

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 1.08e-04.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 4.17e-08 | 1.11e-08 | 0 |
| sentence: fluency (0-1) | 60 | 6.26e-08 | 1.01e-08 | 0 |
| sentence: prosody (0-1) | 60 | 4.17e-08 | 9.04e-09 | 0 |
| sentence: total (0-1) | 60 | 6.26e-08 | 1.11e-08 | 0 |
| sentence: nativeness | 60 | 1.11e-15 | 3.49e-16 | 0 |
| word score (0-10) | 1300 | 4.77e-07 | 5.97e-09 | 0 |
| sound score (0-2) | 5542 | 1.07e-07 | 3.27e-09 | 0 |
| word probability | 1300 | 2.45e-06 | 8.30e-09 | 0 |
| word: sounds | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1300 | 3.29e-07 | 1.31e-09 | 0 |
| word: stress | 540 | 5.23e-06 | 3.24e-08 | 0 |
| sound probability | 5542 | 1.96e-10 | 8.72e-14 | 0 |
| sound: lenient | 5542 | 8.93e-11 | 3.40e-14 | 0 |
| sound: strict | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 540 | 1.08e-04 | 3.20e-07 | 1 |
| timestamps | 18056 | | | 0 |
| "heard instead" | 5542 | | | 0 |

## Where the differences come from

59 of 60 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **within the tolerance on all 60 clips** (largest difference 1.28e-06).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 4.17e-08 | 1.01e-08 | 0 |
| sentence: fluency (0-1) | 60 | 6.26e-08 | 9.74e-09 | 0 |
| sentence: prosody (0-1) | 60 | 4.17e-08 | 7.30e-09 | 0 |
| sentence: total (0-1) | 60 | 6.26e-08 | 1.04e-08 | 0 |
| sentence: nativeness | 60 | 1.11e-15 | 3.49e-16 | 0 |
| word score (0-10) | 1300 | 4.77e-07 | 6.14e-09 | 0 |
| sound score (0-2) | 5542 | 1.07e-07 | 3.29e-09 | 0 |
| word probability | 1300 | 8.39e-07 | 6.03e-09 | 0 |
| word: sounds | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1300 | 3.29e-07 | 1.31e-09 | 0 |
| word: stress | 540 | 6.63e-07 | 2.14e-08 | 0 |
| sound probability | 5542 | 1.96e-10 | 8.72e-14 | 0 |
| sound: lenient | 5542 | 8.93e-11 | 3.40e-14 | 0 |
| sound: strict | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 540 | 1.28e-06 | 1.11e-07 | 0 |
| timestamps | 18056 | | | 0 |
| "heard instead" | 5542 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 2 of 60 clips its own probabilities move by more than 0.0001, by up to 0.002.

Clips over the tolerance, largest difference in any probability:

| clip | C++ against Python | C++ against Python with direct correlation | Python against itself, one part in a million louder |
|---|---|---|---|
| `fleurs-en-train-10447708425565331376` | 1.08e-04 | 2.13e-07 | 2.98e-07 |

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
| word score (0-10) | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1300 | 0.00e+00 | 0.00e+00 | 0 |
| word: stress | 540 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 5542 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 540 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 18056 | | | 0 |
| "heard instead" | 5542 | | | 0 |
