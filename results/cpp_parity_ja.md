# C++ core against Python: ja (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (11.8 minutes, 1664 words, 6102 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-ja.bin` (4.77 MB).

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 2.54e-06.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 4.39e-15 | 4.20e-16 | 0 |
| word score (0-10) | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| word: length factor | 1465 | 0.00e+00 | 0.00e+00 | 0 |
| sound: length | 4024 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6102 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1664 | 2.54e-06 | 3.31e-09 | 0 |
| word: sounds | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 6102 | 3.09e-09 | 1.08e-12 | 0 |
| sound: lenient | 6102 | 3.09e-09 | 1.08e-12 | 0 |
| sound: strict | 6102 | 3.09e-09 | 1.08e-12 | 0 |
| timestamps | 22144 | | | 0 |
| "heard instead" | 6102 | | | 0 |

## Where the differences come from

60 of 60 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **within the tolerance on all 60 clips** (largest difference 2.54e-06).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 4.39e-15 | 4.20e-16 | 0 |
| word score (0-10) | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| word: length factor | 1465 | 0.00e+00 | 0.00e+00 | 0 |
| sound: length | 4024 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6102 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1664 | 2.54e-06 | 3.31e-09 | 0 |
| word: sounds | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 6102 | 3.09e-09 | 1.08e-12 | 0 |
| sound: lenient | 6102 | 3.09e-09 | 1.08e-12 | 0 |
| sound: strict | 6102 | 3.09e-09 | 1.08e-12 | 0 |
| timestamps | 22144 | | | 0 |
| "heard instead" | 6102 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 1 of 60 clips its own probabilities move by more than 0.0001, by up to 0.0063.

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
| word score (0-10) | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| word: length factor | 1465 | 0.00e+00 | 0.00e+00 | 0 |
| sound: length | 4024 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6102 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1664 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 6102 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 6102 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 6102 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 22144 | | | 0 |
| "heard instead" | 6102 | | | 0 |
