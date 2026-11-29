# C++ core against Python: ru (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (10.3 minutes, 1046 words, 6687 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-ru.bin` (7.70 MB).

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 8.33e-02.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 8.88e-16 | 3.03e-16 | 0 |
| word score (0-10) | 1046 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6687 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1046 | 2.52e-03 | 1.26e-05 | 28 |
| word: sounds | 1046 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1046 | 3.99e-07 | 3.20e-09 | 0 |
| word: stress | 764 | 2.55e-03 | 1.75e-05 | 28 |
| sound probability | 6687 | 2.08e-04 | 5.71e-08 | 1 |
| sound: lenient | 6687 | 1.15e-04 | 4.44e-08 | 1 |
| sound: strict | 6687 | 2.09e-06 | 1.97e-08 | 0 |
| syllable: stress | 764 | 8.33e-02 | 5.47e-04 | 90 |
| timestamps | 21188 | | | 0 |
| "heard instead" | 6687 | | | 0 |

## Where the differences come from

47 of 60 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **over the tolerance on 1 clips** (largest difference 2.08e-04).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 8.88e-16 | 3.03e-16 | 0 |
| word score (0-10) | 1046 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6687 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1046 | 1.11e-06 | 1.46e-08 | 0 |
| word: sounds | 1046 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1046 | 3.99e-07 | 3.20e-09 | 0 |
| word: stress | 764 | 1.91e-06 | 1.61e-08 | 0 |
| sound probability | 6687 | 2.08e-04 | 5.71e-08 | 1 |
| sound: lenient | 6687 | 1.15e-04 | 4.44e-08 | 1 |
| sound: strict | 6687 | 2.09e-06 | 1.97e-08 | 0 |
| syllable: stress | 764 | 9.90e-07 | 1.28e-07 | 0 |
| timestamps | 21188 | | | 0 |
| "heard instead" | 6687 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 14 of 60 clips its own probabilities move by more than 0.0001, by up to 0.053.

Clips over the tolerance, largest difference in any probability:

| clip | C++ against Python | C++ against Python with direct correlation | Python against itself, one part in a million louder |
|---|---|---|---|
| `fleurs-ru-train-13244513132010784748` | 8.33e-02 | 6.33e-07 | 3.51e-02 |
| `fleurs-ru-train-11176634530179892166` | 4.65e-02 | 5.96e-07 | 5.31e-02 |
| `fleurs-ru-train-1257962663624962043` | 2.59e-02 | 5.12e-07 | 2.59e-02 |
| `fleurs-ru-train-1336817994951275212` | 1.56e-02 | 4.15e-07 | 1.03e-02 |
| `fleurs-ru-train-11371577050969074827` | 1.30e-02 | 8.88e-07 | 3.90e-03 |
| `fleurs-ru-train-12248158813885351934` | 1.06e-02 | 7.26e-07 | 1.69e-02 |
| `fleurs-ru-train-13942122184358785161` | 9.93e-03 | 1.89e-06 | 1.92e-03 |
| `fleurs-ru-train-14517319144425124257` | 5.18e-03 | 5.71e-07 | 1.90e-02 |
| `fleurs-ru-train-14420592280307541704` | 7.14e-04 | 5.45e-07 | 7.14e-04 |
| `fleurs-ru-train-15595487968695628525` | 4.59e-04 | 6.83e-07 | 1.59e-02 |
| `fleurs-ru-train-13312543742247536246` | 2.55e-04 | 1.82e-06 | 1.74e-04 |
| `fleurs-ru-train-11537573224966048001` | 2.08e-04 | 2.08e-04 | 1.19e-06 |
| `fleurs-ru-train-13557182689275820759` | 1.92e-04 | 5.39e-07 | 1.92e-04 |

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
| word score (0-10) | 1046 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6687 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1046 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1046 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1046 | 0.00e+00 | 0.00e+00 | 0 |
| word: stress | 764 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 6687 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 6687 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 6687 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 764 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 21188 | | | 0 |
| "heard instead" | 6687 | | | 0 |
