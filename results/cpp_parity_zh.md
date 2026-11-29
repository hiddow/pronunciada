# C++ core against Python: zh (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (10.6 minutes, 1121 words, 4975 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-zh.bin` (7.73 MB).

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 3.03e-01.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 3.30e-03 | 7.48e-05 | 4 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 8.81e-03 | 1.57e-04 | 4 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 2.22e-15 | 5.94e-16 | 0 |
| word score (0-10) | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 4975 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1121 | 7.62e-03 | 3.51e-05 | 17 |
| word: sounds | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: tone factor | 1121 | 1.50e-02 | 7.04e-05 | 20 |
| sound probability | 4975 | 1.33e-06 | 8.29e-09 | 0 |
| sound: lenient | 4975 | 1.18e-06 | 8.69e-09 | 0 |
| sound: strict | 4975 | 1.03e-06 | 6.10e-09 | 0 |
| syllable: tone | 2060 | 3.03e-01 | 1.03e-03 | 87 |
| syllable: character score | 2060 | 3.95e-02 | 9.53e-05 | 19 |
| timestamps | 16312 | | | 0 |
| "heard instead" | 4975 | | | 0 |

## Where the differences come from

51 of 60 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **within the tolerance on all 60 clips** (largest difference 1.33e-06).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 5.30e-08 | 8.76e-09 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 2.44e-08 | 4.52e-09 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 2.22e-15 | 5.94e-16 | 0 |
| word score (0-10) | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 4975 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1121 | 4.07e-07 | 7.56e-09 | 0 |
| word: sounds | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: tone factor | 1121 | 3.87e-07 | 8.25e-09 | 0 |
| sound probability | 4975 | 1.33e-06 | 8.29e-09 | 0 |
| sound: lenient | 4975 | 1.18e-06 | 8.69e-09 | 0 |
| sound: strict | 4975 | 1.03e-06 | 6.10e-09 | 0 |
| syllable: tone | 2060 | 1.09e-06 | 6.99e-08 | 0 |
| syllable: character score | 2060 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 16312 | | | 0 |
| "heard instead" | 4975 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 4 of 60 clips its own probabilities move by more than 0.0001, by up to 0.3.

Clips over the tolerance, largest difference in any probability:

| clip | C++ against Python | C++ against Python with direct correlation | Python against itself, one part in a million louder |
|---|---|---|---|
| `fleurs-zh-train-1411943402669964905` | 3.03e-01 | 9.39e-07 | 3.04e-01 |
| `fleurs-zh-train-14950318040972236378` | 2.21e-02 | 3.48e-07 | 8.27e-02 |
| `fleurs-zh-train-4859026948006407027` | 7.71e-03 | 2.31e-07 | 5.19e-06 |
| `fleurs-zh-train-5150526736179840326` | 6.07e-03 | 4.07e-07 | 1.89e-06 |
| `fleurs-zh-train-12374860110200985663` | 1.54e-03 | 8.89e-07 | 5.78e-07 |
| `fleurs-zh-train-15873383445646568866` | 8.59e-04 | 6.35e-07 | 1.22e-06 |
| `fleurs-zh-train-5430828263169154685` | 3.08e-04 | 5.73e-07 | 1.05e-01 |
| `fleurs-zh-train-1939633363407610109` | 3.00e-04 | 5.89e-07 | 1.18e-02 |
| `fleurs-zh-train-4943676382984930629` | 2.54e-04 | 5.27e-07 | 1.29e-06 |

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
| word score (0-10) | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 4975 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| word: tone factor | 1121 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 4975 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 4975 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 4975 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: tone | 2060 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: character score | 2060 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 16312 | | | 0 |
| "heard instead" | 4975 | | | 0 |
