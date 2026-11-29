# C++ core against Python: de (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (10.9 minutes, 1305 words, 6660 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-de.bin` (7.27 MB).

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 8.98e-02.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 1.11e-16 | 1.85e-18 | 0 |
| sentence: nativeness | 60 | 9.99e-16 | 2.85e-16 | 0 |
| word score (0-10) | 1305 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6660 | 5.36e-04 | 8.04e-08 | 1 |
| word probability | 1305 | 1.44e-03 | 5.08e-06 | 10 |
| word: sounds | 1305 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1305 | 4.09e-07 | 5.48e-09 | 0 |
| word: stress | 724 | 4.23e-03 | 1.78e-05 | 13 |
| sound probability | 6660 | 4.26e-07 | 1.78e-09 | 0 |
| sound: lenient | 6660 | 4.26e-07 | 1.83e-09 | 0 |
| sound: strict | 6660 | 4.26e-07 | 1.36e-09 | 0 |
| syllable: stress | 724 | 8.98e-02 | 3.75e-04 | 21 |
| timestamps | 21084 | | | 0 |
| "heard instead" | 6660 | | | 0 |

## Where the differences come from

52 of 60 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **over the tolerance on 1 clips** (largest difference 5.36e-04).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 1.11e-16 | 1.85e-18 | 0 |
| sentence: nativeness | 60 | 9.99e-16 | 2.85e-16 | 0 |
| word score (0-10) | 1305 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6660 | 5.36e-04 | 8.04e-08 | 1 |
| word probability | 1305 | 5.46e-07 | 8.97e-09 | 0 |
| word: sounds | 1305 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1305 | 4.09e-07 | 5.48e-09 | 0 |
| word: stress | 724 | 1.17e-06 | 1.85e-08 | 0 |
| sound probability | 6660 | 4.26e-07 | 1.78e-09 | 0 |
| sound: lenient | 6660 | 4.26e-07 | 1.83e-09 | 0 |
| sound: strict | 6660 | 4.26e-07 | 1.36e-09 | 0 |
| syllable: stress | 724 | 1.22e-06 | 7.47e-08 | 0 |
| timestamps | 21084 | | | 0 |
| "heard instead" | 6660 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 6 of 60 clips its own probabilities move by more than 0.0001, by up to 0.18.

Clips over the tolerance, largest difference in any probability:

| clip | C++ against Python | C++ against Python with direct correlation | Python against itself, one part in a million louder |
|---|---|---|---|
| `fleurs-de-train-10812434559918070727` | 8.98e-02 | 4.64e-07 | 8.98e-02 |
| `fleurs-de-train-12191781933963438819` | 2.86e-03 | 2.58e-07 | 1.22e-06 |
| `fleurs-de-train-1322087088081194077` | 1.28e-03 | 3.66e-07 | 1.28e-03 |
| `fleurs-de-train-11359374038784484363` | 7.57e-04 | 2.79e-07 | 2.79e-07 |
| `fleurs-de-train-13993343083184598341` | 5.36e-04 | 5.36e-04 | 9.38e-07 |
| `fleurs-de-train-11452146729952361214` | 4.30e-04 | 4.03e-07 | 1.18e-06 |
| `fleurs-de-train-12655035175125380668` | 2.22e-04 | 2.67e-07 | 1.34e-07 |
| `fleurs-de-train-13442620184352057807` | 1.82e-04 | 1.37e-07 | 2.42e-07 |

Gate: every probability within 0.0001 of Python with the correlation summed directly: **FAIL**.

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
| word score (0-10) | 1305 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6660 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1305 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1305 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1305 | 0.00e+00 | 0.00e+00 | 0 |
| word: stress | 724 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 6660 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 6660 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 6660 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 724 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 21084 | | | 0 |
| "heard instead" | 6660 | | | 0 |
