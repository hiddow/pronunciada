# C++ core against Python: fr (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (11.7 minutes, 1494 words, 5734 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-fr.bin` (2.50 MB).

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 1.10e-03.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 1.89e-15 | 3.00e-16 | 0 |
| word score (0-10) | 1494 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 5734 | 1.10e-03 | 1.91e-07 | 1 |
| word probability | 1494 | 3.49e-07 | 2.29e-09 | 0 |
| word: sounds | 1494 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1494 | 6.28e-07 | 2.98e-09 | 0 |
| sound probability | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 19372 | | | 0 |
| "heard instead" | 5734 | | | 0 |

## Where the differences come from

59 of 60 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **over the tolerance on 1 clips** (largest difference 1.10e-03).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 1.89e-15 | 3.00e-16 | 0 |
| word score (0-10) | 1494 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 5734 | 1.10e-03 | 1.91e-07 | 1 |
| word probability | 1494 | 3.49e-07 | 2.29e-09 | 0 |
| word: sounds | 1494 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1494 | 6.28e-07 | 2.98e-09 | 0 |
| sound probability | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 19372 | | | 0 |
| "heard instead" | 5734 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 0 of 60 clips its own probabilities move by more than 0.0001.

Clips over the tolerance, largest difference in any probability:

| clip | C++ against Python | C++ against Python with direct correlation | Python against itself, one part in a million louder |
|---|---|---|---|
| `fleurs-fr-train-1221853642798676695` | 1.10e-03 | 1.10e-03 | 2.47e-08 |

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
| word score (0-10) | 1494 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1494 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1494 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1494 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 5734 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 19372 | | | 0 |
| "heard instead" | 5734 | | | 0 |
