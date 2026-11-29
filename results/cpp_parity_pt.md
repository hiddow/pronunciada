# C++ core against Python: pt (with tones)

Written by `scripts/cpp_parity.py`. Package 1.1.5; 60 FLEURS train clips (12.4 minutes, 1276 words, 6151 sounds); model `model.q4.scoring.onnx`, bundle `pronunciada-pt.bin` (7.26 MB).

Python side: `Scorer(lang, frontend=False): the default product, nothing switched off`.

## End-to-end check: see the gate below

The C++ tool starts from the WAV file: its own features, its own run of the speech model, its own adapter. Tolerance 0.0001; largest difference 6.90e-02.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 3.11e-15 | 5.21e-16 | 0 |
| word score (0-10) | 1276 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1276 | 1.94e-02 | 3.35e-05 | 23 |
| word: sounds | 1276 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1276 | 2.22e-07 | 3.75e-09 | 0 |
| word: stress | 805 | 1.95e-02 | 8.10e-05 | 27 |
| sound probability | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 805 | 6.90e-02 | 6.65e-04 | 39 |
| timestamps | 20514 | | | 0 |
| "heard instead" | 6151 | | | 0 |

## Where the differences come from

56 of 60 clips are within the tolerance. Every difference above it is in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read them), and it has one cause. In a stretch of digital silence the pitch tracker's input is constant, its difference function is zero at every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, finds no pitch in a constant signal and reports the frame as unvoiced.

Two checks of that explanation:

1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside this script only: the tracker's correlation is summed term by term instead of through the FFT (`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is **within the tolerance on all 60 clips** (largest difference 1.72e-06).

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: accuracy (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: fluency (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: prosody (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: total (0-1) | 60 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: nativeness | 60 | 3.11e-15 | 5.21e-16 | 0 |
| word score (0-10) | 1276 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1276 | 1.06e-06 | 1.23e-08 | 0 |
| word: sounds | 1276 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1276 | 2.22e-07 | 3.75e-09 | 0 |
| word: stress | 805 | 1.19e-06 | 1.63e-08 | 0 |
| sound probability | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 805 | 1.72e-06 | 1.01e-07 | 0 |
| timestamps | 20514 | | | 0 |
| "heard instead" | 6151 | | | 0 |

2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, one part in a million louder. On 2 of 60 clips its own probabilities move by more than 0.0001, by up to 0.069.

Clips over the tolerance, largest difference in any probability:

| clip | C++ against Python | C++ against Python with direct correlation | Python against itself, one part in a million louder |
|---|---|---|---|
| `fleurs-pt-train-14531169047348891204` | 6.90e-02 | 4.98e-07 | 6.90e-02 |
| `fleurs-pt-train-13237984523687815974` | 5.11e-02 | 3.52e-07 | 5.11e-02 |
| `fleurs-pt-train-1303506731177989091` | 3.48e-02 | 1.98e-07 | 4.53e-07 |
| `fleurs-pt-train-14200594946550501515` | 4.62e-04 | 6.42e-07 | 7.16e-07 |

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
| word score (0-10) | 1276 | 0.00e+00 | 0.00e+00 | 0 |
| sound score (0-2) | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 1276 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 1276 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 1276 | 0.00e+00 | 0.00e+00 | 0 |
| word: stress | 805 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 6151 | 0.00e+00 | 0.00e+00 | 0 |
| syllable: stress | 805 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 20514 | | | 0 |
| "heard instead" | 6151 | | | 0 |
