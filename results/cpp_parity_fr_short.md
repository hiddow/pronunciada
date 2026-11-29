# C++ core against Python: fr (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 30 FLEURS train clips (1.0 minutes, 60 words, 215 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-fr.bin` (3.11 MB).

Short clips: each recording cut to 0.9 s of speech (plus 0.2 s), scored against the first two words of its target, so that the French carrier recordings are used (the Python scorer takes the carrier path on 25 of these 30 clips). The parity is a check of the numbers, not of the scores' meaning.

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 1.52e-06.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 30 | 5.57e-08 | 3.79e-09 | 0 |
| sentence: nativeness | 30 | 2.05e-07 | 4.25e-08 | 0 |
| word score (0-10) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 215 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 60 | 1.12e-06 | 3.06e-08 | 0 |
| word: sounds | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 60 | 1.52e-06 | 8.87e-08 | 0 |
| sound probability | 215 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 215 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 215 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 732 | | | 0 |
| "heard instead" | 215 | | | 0 |

## Where the differences come from

30 of 30 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **within the tolerance on all 30 clips** (largest difference 1.52e-06).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 30 | 5.57e-08 | 3.79e-09 | 0 |
| sentence: nativeness | 30 | 2.05e-07 | 4.25e-08 | 0 |
| word score (0-10) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 215 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 60 | 1.12e-06 | 3.06e-08 | 0 |
| word: sounds | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 60 | 1.52e-06 | 8.87e-08 | 0 |
| sound probability | 215 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 215 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 215 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 732 | | | 0 |
| "heard instead" | 215 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 0 of 30 clips its own probabilities move by more than 0.0001.

Gate: every probability within 0.0001 of Python with the correlation summed directly: **PASS**.

## How far this configuration is from the default product

Python against Python: the configuration above compared with `Scorer(lang, frontend=False)` and nothing switched off. "Over the tolerance" counts values that differ by more than 0.0001.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 30 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 30 | 0.00e+00 | 0.00e+00 | 0 |
| word score (0-10) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 215 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 60 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 215 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 215 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 215 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 732 | | | 0 |
| "heard instead" | 215 | | | 0 |
